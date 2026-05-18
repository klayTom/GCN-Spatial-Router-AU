import argparse
import json
import math
import random
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel
from tqdm.auto import tqdm
from transformers import CLIPModel, CLIPProcessor

from fineface.au_attention import AUAttnProcessor, hack_unet_attn_layers
from fineface.fineface_pipeline import AUEncoder


def ensure_pillow_compat() -> None:
    # LibreFace still references the deprecated Image.ANTIALIAS constant.
    if hasattr(Image, "ANTIALIAS"):
        return
    resampling = getattr(Image, "Resampling", None)
    if resampling is not None:
        Image.ANTIALIAS = resampling.LANCZOS
        return
    if hasattr(Image, "LANCZOS"):
        Image.ANTIALIAS = Image.LANCZOS
        return
    Image.ANTIALIAS = Image.BICUBIC


ensure_pillow_compat()

try:
    import libreface
    from libreface.AU_Recognition.inference import get_au_intensities_and_detect_aus
    from libreface.detect_mediapipe_image import get_aligned_image
except ImportError:
    libreface = None
    get_au_intensities_and_detect_aus = None
    get_aligned_image = None

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None


AU_IDS = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]
AFFECTNET_AU_COLUMNS = [f"AU{au}_rec" for au in AU_IDS]
DISFA_AU_COLUMNS = [f"au{au}" for au in AU_IDS]
DEFAULT_PROMPTS = [
    "a close-up portrait of a man in a park",
    "a close-up portrait of a woman in a park",
    "a close-up portrait of a young boy outdoors",
    "a close-up portrait of a young girl outdoors",
    "a close-up portrait of a man at the beach",
    "a close-up portrait of a woman at the beach",
    "A centered, front-facing headshot of an Asian woman",
    "A front-facing portrait of a middle-aged woman",
    "a close-up portrait of a man in a santa hat",
    "a close-up portrait of a woman in a santa hat",
    "a close up of a person wearing a jacket",
    "a close up of a woman with blue eyes",
    "a close up of a child's face with blue eyes",
    "a symmetrical face photo",
    "a close-up portrait of Barack Obama",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paper-style evaluation script for FineFace checkpoints.")
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, required=True, help="Path to checkpoint-* directory.")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--prompt_file", type=str, default=None, help="Optional text file with one prompt per line.")
    parser.add_argument(
        "--prompt_source",
        type=str,
        default="mixed",
        choices=["handcrafted", "dataset", "mixed"],
        help="Prompt source. The paper used handcrafted and dataset-sampled prompts.",
    )
    parser.add_argument("--num_prompts", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--au_scale", type=float, default=1.0)
    parser.add_argument("--negative_prompt", type=str, default=None)
    parser.add_argument(
        "--eval_modes",
        nargs="+",
        default=["individual", "combination"],
        choices=["individual", "combination"],
    )
    parser.add_argument("--individual_intensities", nargs="+", type=float, default=[1, 2, 3, 4, 5])
    parser.add_argument("--num_combination_conditions", type=int, default=50)
    parser.add_argument(
        "--combination_source",
        type=str,
        default="dataset",
        choices=["dataset", "random"],
        help="The paper used 50 combination conditions; dataset mode samples them from training AU labels.",
    )
    parser.add_argument("--clip_model_name", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--skip_clip_metric", action="store_true")
    parser.add_argument("--skip_arcface_metric", action="store_true")
    parser.add_argument("--arcface_device", type=str, default=None)
    parser.add_argument("--arcface_model_name", type=str, default="buffalo_l")
    parser.add_argument("--arcface_model_dir", type=str, default=None)
    parser.add_argument("--arcface_det_size", nargs=2, type=int, default=[640, 640])
    parser.add_argument("--skip_au_metric", action="store_true")
    parser.add_argument("--libreface_device", type=str, default=None)
    parser.add_argument("--libreface_temp_dir", type=str, default=None)
    parser.add_argument("--libreface_weights_dir", type=str, default=None)
    parser.add_argument("--tensorboard", action="store_true", help="Write metrics and sample images to TensorBoard.")
    parser.add_argument("--tb_max_logged_images", type=int, default=64)
    parser.add_argument("--affectnet_csv_path", type=str, default=None)
    parser.add_argument("--disfa_label_path", type=str, default=None)
    parser.add_argument("--disfa_captions_file", type=str, default=None)
    return parser.parse_args()


def resolve_device(device_str: str) -> torch.device:
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    mapping = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    return mapping[dtype_name]


def slugify(value: str, max_length: int = 80) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_")
    return (slug or "item")[:max_length]


def dedupe_keep_order(items: Sequence[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def load_prompts_from_file(path: Path) -> List[str]:
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [prompt for prompt in prompts if prompt]


def load_dataset_prompt_pool(args: argparse.Namespace) -> List[str]:
    prompts: List[str] = []

    if args.disfa_captions_file and Path(args.disfa_captions_file).exists():
        df = pd.read_csv(args.disfa_captions_file)
        if "caption" in df.columns:
            prompts.extend(str(value).strip() for value in df["caption"].dropna().tolist())

    if args.affectnet_csv_path and Path(args.affectnet_csv_path).exists():
        df = pd.read_csv(args.affectnet_csv_path)
        if {"HasFace", "IsPhoto", "IsReal", "TextDescription"}.issubset(df.columns):
            df = df[~df["HasFace"].isnull()]
            df = df[df["IsPhoto"] & df["IsReal"]]
            prompts.extend(str(value).strip() for value in df["TextDescription"].dropna().tolist())

    prompts = [prompt for prompt in prompts if prompt]
    return dedupe_keep_order(prompts)


def build_prompt_list(args: argparse.Namespace) -> List[str]:
    if args.prompt_file is not None:
        prompt_path = Path(args.prompt_file)
        prompts = load_prompts_from_file(prompt_path)
        if len(prompts) < args.num_prompts:
            raise ValueError(f"Prompt file only contains {len(prompts)} prompts, but {args.num_prompts} are required.")
        return prompts[: args.num_prompts]

    rng = random.Random(args.seed)
    handcrafted = DEFAULT_PROMPTS.copy()
    dataset_prompts = load_dataset_prompt_pool(args)

    prompts: List[str] = []
    if args.prompt_source == "handcrafted":
        prompts = handcrafted
    elif args.prompt_source == "dataset":
        prompts = dataset_prompts
    else:
        rng.shuffle(handcrafted)
        prompts.extend(handcrafted[: max(1, args.num_prompts // 2)])
        if dataset_prompts:
            prompts.extend(rng.sample(dataset_prompts, min(len(dataset_prompts), args.num_prompts)))
        prompts.extend(handcrafted)

    prompts = dedupe_keep_order([prompt for prompt in prompts if prompt])
    if len(prompts) < args.num_prompts:
        raise ValueError(
            f"Only found {len(prompts)} prompts. Provide --prompt_file or dataset metadata paths to reach {args.num_prompts} prompts."
        )
    return prompts[: args.num_prompts]


def normalize_to_range(arr: pd.Series, new_max: float = 1.0) -> pd.Series:
    current_min = arr.min()
    current_max = arr.max()
    if current_max == current_min:
        return pd.Series(np.zeros(len(arr), dtype=np.float32), index=arr.index)
    return ((arr - current_min) / (current_max - current_min)) * new_max


def prepare_affectnet_dataframe(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_columns = {
        "HasFace",
        "IsPhoto",
        "IsReal",
        "ImageResolutionX",
        "ImageResolutionY",
        *AFFECTNET_AU_COLUMNS,
    }
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"AffectNet metadata is missing columns: {sorted(missing)}")

    df = df[~df["HasFace"].isnull()]
    df = df[df["IsPhoto"] & df["IsReal"]]
    df = df[(df["ImageResolutionX"] >= 512) & (df["ImageResolutionY"] > 512)]
    df = df[df.loc[:, "AU1_rec":"AU26_rec"].max(axis=1) > 0.2].copy()

    mult_scale = 1.8
    df["AU1_rec"] = normalize_to_range(df["AU1_rec"] ** mult_scale, df["AU1_rec"].max())
    df["AU4_rec"] = normalize_to_range(df["AU4_rec"] ** mult_scale, df["AU4_rec"].max())

    mult_scale, amp_scale = 0.8, 1.8
    df["AU15_rec"] = normalize_to_range(df["AU15_rec"] ** mult_scale, df["AU17_rec"].max()) * amp_scale
    df["AU17_rec"] = normalize_to_range(df["AU17_rec"] ** mult_scale, df["AU17_rec"].max()) * amp_scale
    df["AU20_rec"] = normalize_to_range(df["AU20_rec"] ** mult_scale, df["AU20_rec"].max()) * amp_scale

    df.loc[:, "AU1_rec":"AU26_rec"] = 5 * df.loc[:, "AU1_rec":"AU26_rec"]
    au_values = df.loc[:, "AU1_rec":"AU26_rec"].copy()
    au_values[au_values < 1.1] = 0
    df.loc[:, "AU1_rec":"AU26_rec"] = au_values
    return df


def read_disfa_au_file(file_name: Path, au_name: str) -> pd.DataFrame:
    df = pd.read_table(file_name, header=None, sep=None, engine="python", names=["index", au_name])
    return df.drop(columns=["index"])


def load_disfa_combinations(label_path: Path) -> List[np.ndarray]:
    subjects = sorted(path.name for path in label_path.glob("S*"))
    rows: List[np.ndarray] = []
    for subject in subjects:
        au_dfs = []
        for au_name in DISFA_AU_COLUMNS:
            file_name = label_path / subject / f"{subject}_{au_name}.txt"
            au_dfs.append(read_disfa_au_file(file_name, au_name))
        subject_df = pd.concat(au_dfs, axis=1)
        rows.extend(subject_df[DISFA_AU_COLUMNS].to_numpy(dtype=np.float32))
    return rows


def load_dataset_combinations(args: argparse.Namespace) -> List[Dict[str, float]]:
    conditions: List[np.ndarray] = []

    if args.affectnet_csv_path and Path(args.affectnet_csv_path).exists():
        affectnet_df = prepare_affectnet_dataframe(Path(args.affectnet_csv_path))
        conditions.extend(affectnet_df[AFFECTNET_AU_COLUMNS].to_numpy(dtype=np.float32))

    if args.disfa_label_path and Path(args.disfa_label_path).exists():
        conditions.extend(load_disfa_combinations(Path(args.disfa_label_path)))

    deduped: List[Dict[str, float]] = []
    seen = set()
    for condition in conditions:
        condition = np.asarray(condition, dtype=np.float32)
        active = int((condition > 0).sum())
        if active < 2:
            continue
        key = tuple(np.round(condition, 3).tolist())
        if key in seen:
            continue
        seen.add(key)
        deduped.append({f"AU{au}": float(value) for au, value in zip(AU_IDS, condition) if float(value) > 0})
    return deduped


def random_combination_conditions(num_conditions: int, seed: int) -> List[Dict[str, float]]:
    rng = random.Random(seed)
    conditions: List[Dict[str, float]] = []
    seen = set()
    while len(conditions) < num_conditions:
        n_active = rng.randint(2, min(5, len(AU_IDS)))
        active_aus = rng.sample(AU_IDS, n_active)
        condition = {f"AU{au}": 0.0 for au in AU_IDS}
        for au in active_aus:
            condition[f"AU{au}"] = float(rng.choice([1, 2, 3, 4, 5]))
        key = tuple(condition[f"AU{au}"] for au in AU_IDS)
        if key in seen:
            continue
        seen.add(key)
        conditions.append({key_: value for key_, value in condition.items() if value > 0})
    return conditions


def build_combination_conditions(args: argparse.Namespace) -> List[Dict[str, float]]:
    if args.combination_source == "dataset":
        pool = load_dataset_combinations(args)
        if len(pool) >= args.num_combination_conditions:
            rng = random.Random(args.seed)
            return rng.sample(pool, args.num_combination_conditions)
    return random_combination_conditions(args.num_combination_conditions, args.seed)


def build_individual_conditions(intensities: Sequence[float]) -> List[Dict[str, Any]]:
    conditions: List[Dict[str, Any]] = []
    for au in AU_IDS:
        for intensity in intensities:
            conditions.append(
                {
                    "label": f"AU{au}_intensity_{str(intensity).replace('.', '_')}",
                    "aus": {f"AU{au}": float(intensity)},
                }
            )
    return conditions


class LocalFineFacePipeline:
    def __init__(
        self,
        base_model: str,
        checkpoint_dir: Path,
        device: torch.device,
        torch_dtype: torch.dtype,
    ) -> None:
        self.device = device
        self.torch_dtype = torch_dtype
        self.checkpoint_dir = checkpoint_dir
        self.au_dict = {f"AU{au}": 0.0 for au in AU_IDS}

        attn_path = checkpoint_dir / "attn_processors.ckpt"
        encoder_path = checkpoint_dir / "au_encoder.ckpt"
        lora_path = checkpoint_dir / "pytorch_lora_weights.safetensors"

        if not attn_path.exists():
            raise FileNotFoundError(f"Missing AU adapter checkpoint: {attn_path}")
        if not encoder_path.exists():
            raise FileNotFoundError(f"Missing AU encoder checkpoint: {encoder_path}")
        if not lora_path.exists():
            raise FileNotFoundError(f"Missing LoRA weights: {lora_path}")

        unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet", torch_dtype=torch_dtype)
        unet.set_default_attn_processor()
        hack_unet_attn_layers(unet, AUAttnProcessor)
        attn_state = torch.load(attn_path, map_location="cpu")
        self.use_spatial_gate = any("query_gate" in key for key in attn_state.keys())
        unet.load_state_dict(attn_state, strict=False)
        unet.load_attn_procs(str(checkpoint_dir), weight_name=lora_path.name, adapter_name="unet")

        self.pipe = StableDiffusionPipeline.from_pretrained(
            base_model,
            unet=unet,
            torch_dtype=torch_dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)

        encoder_state = torch.load(encoder_path, map_location="cpu")
        self.au_encoder = AUEncoder.from_state_dict(
            encoder_state,
            number_of_aus=len(AU_IDS),
            clip_dim=self.pipe.unet.config.cross_attention_dim,
        ).to(device=device, dtype=torch.float32)
        self.au_encoder.eval()

    def encode_aus(self, aus: Optional[Dict[str, float]]) -> torch.Tensor:
        merged = self.au_dict.copy()
        if aus:
            merged.update(aus)
        values = torch.tensor([list(merged.values())], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            cond = self.au_encoder(values)
            uncond = self.au_encoder(torch.zeros_like(values))
        return torch.cat([uncond, cond], dim=0).to(dtype=self.torch_dtype), torch.cat([torch.zeros_like(values), values], dim=0)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        aus: Optional[Dict[str, float]],
        seed: int,
        num_inference_steps: int,
        guidance_scale: float,
        au_scale: float,
        height: int,
        width: int,
        negative_prompt: Optional[str],
    ) -> Image.Image:
        generator = torch.Generator(device=self.device).manual_seed(seed)
        au_embedding, raw_aus = self.encode_aus(aus)
        cross_attention_kwargs = {"au_embedding": au_embedding, "au_scale": au_scale}
        if self.use_spatial_gate:
            cross_attention_kwargs["raw_aus"] = raw_aus
        autocast_context = (
            torch.autocast(device_type=self.device.type, dtype=self.torch_dtype)
            if self.device.type == "cuda" and self.torch_dtype != torch.float32
            else nullcontext()
        )
        with autocast_context:
            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                cross_attention_kwargs=cross_attention_kwargs,
            )
        return result.images[0]


class ClipImageSimilarity:
    def __init__(self, model_name: str, device: torch.device) -> None:
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def score(self, image_a: Image.Image, image_b: Image.Image) -> float:
        inputs = self.processor(images=[image_a, image_b], return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        features = self.model.get_image_features(pixel_values=pixel_values)
        features = F.normalize(features, dim=-1)
        return float(torch.sum(features[0] * features[1]).item())


class ArcFaceCosineSimilarity:
    def __init__(
        self,
        model_name: str,
        device: str,
        det_size: Sequence[int],
        model_dir: Optional[Path],
    ) -> None:
        if FaceAnalysis is None:
            raise ImportError(
                "insightface is not installed. Install it with `pip install insightface onnxruntime-gpu` "
                "or use --skip_arcface_metric."
            )

        requested_device = device.lower()
        if requested_device.startswith("cuda"):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if ":" in requested_device:
                ctx_id = int(requested_device.split(":", 1)[1])
            else:
                ctx_id = 0
        else:
            providers = ["CPUExecutionProvider"]
            ctx_id = -1

        face_analysis_kwargs = {
            "name": model_name,
            "providers": providers,
        }
        if model_dir is not None:
            face_analysis_kwargs["root"] = str(model_dir)

        self.model = FaceAnalysis(**face_analysis_kwargs)
        self.model.prepare(ctx_id=ctx_id, det_size=tuple(int(x) for x in det_size))
        self.success_count = 0
        self.failure_count = 0
        self.failure_examples: List[str] = []

    def get_stats(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "failure_examples": self.failure_examples[:10],
        }

    @staticmethod
    def _to_bgr(image: Image.Image) -> np.ndarray:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return rgb[:, :, ::-1].copy()

    @staticmethod
    def _select_primary_face(faces: Sequence[Any]) -> Optional[Any]:
        if not faces:
            return None
        return max(
            faces,
            key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])),
        )

    def _extract_embedding(self, image: Image.Image) -> Optional[np.ndarray]:
        faces = self.model.get(self._to_bgr(image))
        face = self._select_primary_face(faces)
        if face is None:
            return None
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            embedding = getattr(face, "embedding", None)
            if embedding is None:
                return None
            norm = np.linalg.norm(embedding)
            if norm <= 0:
                return None
            embedding = embedding / norm
        return np.asarray(embedding, dtype=np.float32)

    @torch.no_grad()
    def score(
        self,
        image_a: Image.Image,
        image_b: Image.Image,
        sample_id: Optional[str] = None,
    ) -> Optional[float]:
        try:
            embedding_a = self._extract_embedding(image_a)
            embedding_b = self._extract_embedding(image_b)
            if embedding_a is None or embedding_b is None:
                self.failure_count += 1
                if len(self.failure_examples) < 10:
                    self.failure_examples.append(f"{sample_id or 'sample'}: no face embedding")
                return None
            self.success_count += 1
            return float(np.dot(embedding_a, embedding_b))
        except Exception as exc:
            self.failure_count += 1
            if len(self.failure_examples) < 10:
                self.failure_examples.append(f"{sample_id or 'sample'}: {exc}")
            return None


class LibreFaceAUEstimator:
    def __init__(self, device: str, temp_dir: Path, weights_dir: Optional[Path]) -> None:
        if libreface is None or get_au_intensities_and_detect_aus is None or get_aligned_image is None:
            raise ImportError("libreface is not installed. Install it with `pip install libreface` or use --skip_au_metric.")
        self.device = device
        self.temp_dir = temp_dir
        self.weights_dir = weights_dir
        self.disabled = False
        self.warned = False
        self.success_count = 0
        self.failure_count = 0
        self.failure_examples: List[str] = []
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _is_fatal_error(exc: Exception) -> bool:
        message = str(exc).lower()
        fatal_markers = [
            "combined_resnet.pt",
            "weights could not be loaded",
            "weights could not be downloaded",
            "cannot retrieve the public link",
            "failed to retrieve file url",
            "gdown",
            "weights_download_dir",
            "no such file or directory",
        ]
        return any(marker in message for marker in fatal_markers)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "enabled": not self.disabled,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "failure_examples": self.failure_examples[:10],
        }

    def predict(self, image_path: Path) -> Optional[np.ndarray]:
        if self.disabled:
            return None

        weights_root = str(self.weights_dir) if self.weights_dir is not None else "./weights_libreface"

        try:
            aligned_image_path, _, _ = get_aligned_image(
                str(image_path),
                temp_dir=str(self.temp_dir),
                verbose=False,
            )
            _, au_intensities = get_au_intensities_and_detect_aus(
                aligned_image_path,
                device=self.device,
                weights_download_dir=weights_root,
            )
        except Exception as exc:
            self.failure_count += 1
            if len(self.failure_examples) < 10:
                self.failure_examples.append(f"{image_path.name}: {exc}")

            if self._is_fatal_error(exc):
                self.disabled = True
                weights_root = self.weights_dir if self.weights_dir is not None else Path("./weights_libreface").resolve()
                expected_weight = weights_root / "AU_Recognition" / "weights" / "combined_resnet.pt"
                if not self.warned:
                    self.warned = True
                    print(
                        "Warning: LibreFace AU metric has been disabled because model weights could not be loaded.\n"
                        f"Reason: {exc}\n"
                        "You can still finish generation and CLIP-I evaluation.\n"
                        "If you want AU MSE, manually place the LibreFace AU checkpoint here and rerun:\n"
                        f"  {expected_weight}\n"
                        "Then pass --libreface_weights_dir to that weights root directory."
                    )
            elif self.failure_count <= 5:
                print(
                    "Warning: LibreFace failed on one image, skipping AU MSE for this sample only.\n"
                    f"Image: {image_path}\n"
                    f"Reason: {exc}"
                )
            return None
        if au_intensities is None:
            self.failure_count += 1
            if len(self.failure_examples) < 10:
                self.failure_examples.append(f"{image_path.name}: returned no AU intensities")
            return None
        values = extract_au_values(au_intensities)
        if values is None:
            self.failure_count += 1
            if len(self.failure_examples) < 10:
                self.failure_examples.append(f"{image_path.name}: failed to parse AU intensities")
            return None
        self.success_count += 1
        return values


def extract_au_values(row: Dict[str, Any]) -> Optional[np.ndarray]:
    normalized = {str(key): value for key, value in row.items()}
    extracted: List[float] = []

    for au in AU_IDS:
        candidates = [
            f"au_{au}_intensity",
            f"au_{au:02d}_intensity",
            f"AU{au}",
            f"AU{au:02d}",
            f"AU{au}_r",
            f"AU{au:02d}_r",
            f"AU{au}_rec",
            f"AU{au:02d}_rec",
            f"au{au}",
            f"au{au:02d}",
            f"au{au}_r",
            f"au{au:02d}_r",
            f"au{au}_rec",
            f"au{au:02d}_rec",
        ]
        value = None
        for candidate in candidates:
            if candidate in normalized:
                value = normalized[candidate]
                break
        if value is None:
            for key, candidate_value in normalized.items():
                digits = re.sub(r"\D", "", key)
                if digits and int(digits) == au:
                    value = candidate_value
                    break
        if value is None:
            return None
        extracted.append(float(value))

    return np.asarray(extracted, dtype=np.float32)


def aus_to_vector(aus: Optional[Dict[str, float]]) -> np.ndarray:
    values = np.zeros(len(AU_IDS), dtype=np.float32)
    if aus is None:
        return values
    for index, au in enumerate(AU_IDS):
        values[index] = float(aus.get(f"AU{au}", 0.0))
    return values


def compute_au_metrics(predicted_aus: np.ndarray, target_aus: np.ndarray) -> Dict[str, float]:
    diff = predicted_aus - target_aus
    squared_error = diff ** 2
    return {
        "au_mse": float(np.mean(squared_error)),
        "au_l2": float(np.linalg.norm(diff, ord=2)),
    }


def mean_or_none(values: List[Optional[float]]) -> Optional[float]:
    filtered = [value for value in values if value is not None and not math.isnan(value)]
    if not filtered:
        return None
    return float(np.mean(filtered))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def maybe_make_writer(args: argparse.Namespace, output_dir: Path) -> Optional[Any]:
    if not args.tensorboard:
        return None
    if SummaryWriter is None:
        raise ImportError("TensorBoard is not installed. Install it with `pip install tensorboard`.")
    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))
    writer.add_text("config", json.dumps(vars(args), ensure_ascii=False, indent=2))
    return writer


def maybe_log_image(writer: Optional[Any], tag: str, image: Image.Image, step: int, state: Dict[str, int], max_images: int) -> None:
    if writer is None or state["count"] >= max_images:
        return
    writer.add_image(tag, np.asarray(image), step, dataformats="HWC")
    state["count"] += 1


def evaluate_mode(
    mode_name: str,
    prompts: List[str],
    conditions: List[Dict[str, Any]],
    pipeline: LocalFineFacePipeline,
    args: argparse.Namespace,
    clip_metric: Optional[ClipImageSimilarity],
    arcface_metric: Optional[ArcFaceCosineSimilarity],
    au_estimator: Optional[LibreFaceAUEstimator],
    writer: Optional[Any],
    image_log_state: Dict[str, int],
    output_dir: Path,
) -> List[Dict[str, Any]]:
    mode_dir = output_dir / mode_name
    mode_dir.mkdir(parents=True, exist_ok=True)
    neutral_dir = output_dir / "neutral"
    neutral_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    total_items = len(prompts) * len(conditions)
    progress = tqdm(total=total_items, desc=f"Evaluating {mode_name}", dynamic_ncols=True)

    try:
        for prompt_index, prompt in enumerate(prompts):
            prompt_slug = f"{prompt_index:02d}_{slugify(prompt, max_length=60)}"
            prompt_dir = mode_dir / prompt_slug
            prompt_dir.mkdir(parents=True, exist_ok=True)

            prompt_seed = args.seed + prompt_index
            neutral_image = pipeline.generate(
                prompt=prompt,
                aus={},
                seed=prompt_seed,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                au_scale=args.au_scale,
                height=args.height,
                width=args.width,
                negative_prompt=args.negative_prompt,
            )
            neutral_path = neutral_dir / f"{prompt_slug}.png"
            neutral_image.save(neutral_path)
            maybe_log_image(
                writer,
                f"{mode_name}/neutral/{prompt_slug}",
                neutral_image,
                prompt_index,
                image_log_state,
                args.tb_max_logged_images,
            )

            for condition_index, condition in enumerate(conditions):
                image = pipeline.generate(
                    prompt=prompt,
                    aus=condition["aus"],
                    seed=prompt_seed,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    au_scale=args.au_scale,
                    height=args.height,
                    width=args.width,
                    negative_prompt=args.negative_prompt,
                )

                image_path = prompt_dir / f"{condition_index:03d}_{condition['label']}.png"
                image.save(image_path)
                maybe_log_image(
                    writer,
                    f"{mode_name}/{prompt_slug}/{condition['label']}",
                    image,
                    condition_index,
                    image_log_state,
                    args.tb_max_logged_images,
                )

                clip_i = None
                if clip_metric is not None:
                    clip_i = clip_metric.score(neutral_image, image)

                arcface_cosine = None
                if arcface_metric is not None:
                    arcface_cosine = arcface_metric.score(
                        neutral_image,
                        image,
                        sample_id=f"{mode_name}:{prompt_index}:{condition_index}",
                    )

                predicted_aus = None
                au_mse = None
                au_l2 = None
                if au_estimator is not None:
                    predicted_aus = au_estimator.predict(image_path)
                    if predicted_aus is not None:
                        target = aus_to_vector(condition["aus"])
                        au_metrics = compute_au_metrics(predicted_aus, target)
                        au_mse = au_metrics["au_mse"]
                        au_l2 = au_metrics["au_l2"]

                record = {
                    "mode": mode_name,
                    "prompt_index": prompt_index,
                    "prompt": prompt,
                    "seed": prompt_seed,
                    "condition_index": condition_index,
                    "condition_label": condition["label"],
                    "aus": condition["aus"],
                    "image_path": str(image_path),
                    "neutral_image_path": str(neutral_path),
                    "clip_i": clip_i,
                    "arcface_cosine": arcface_cosine,
                    "au_mse": au_mse,
                    "au_l2": au_l2,
                    "predicted_aus": predicted_aus.tolist() if predicted_aus is not None else None,
                }
                records.append(record)
                progress.update(1)
                progress.set_postfix(prompt=prompt_index + 1, condition=condition_index + 1)
    finally:
        progress.close()
    return records


def save_records(records: List[Dict[str, Any]], path: Path) -> None:
    serializable = []
    for record in records:
        row = record.copy()
        row["aus"] = json.dumps(row["aus"], ensure_ascii=False, sort_keys=True)
        row["predicted_aus"] = json.dumps(row["predicted_aus"], ensure_ascii=False) if row["predicted_aus"] is not None else ""
        serializable.append(row)
    pd.DataFrame(serializable).to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    torch_dtype = resolve_dtype(args.dtype, device)
    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = build_prompt_list(args)
    pipeline = LocalFineFacePipeline(
        base_model=args.pretrained_model_name_or_path,
        checkpoint_dir=checkpoint_dir,
        device=device,
        torch_dtype=torch_dtype,
    )

    clip_metric = None if args.skip_clip_metric else ClipImageSimilarity(args.clip_model_name, device)

    arcface_metric = None
    if not args.skip_arcface_metric:
        if FaceAnalysis is None:
            print(
                "Warning: insightface is not installed, skipping ArcFace cosine similarity. "
                "Install it with `pip install insightface onnxruntime-gpu`."
            )
        else:
            arcface_device = args.arcface_device or ("cuda:0" if device.type == "cuda" else "cpu")
            arcface_metric = ArcFaceCosineSimilarity(
                model_name=args.arcface_model_name,
                device=arcface_device,
                det_size=args.arcface_det_size,
                model_dir=Path(args.arcface_model_dir).expanduser().resolve() if args.arcface_model_dir else None,
            )

    au_estimator = None
    if not args.skip_au_metric:
        if libreface is None:
            print("Warning: libreface is not installed, skipping AU MSE. Install it with `pip install libreface`.")
        else:
            libreface_device = args.libreface_device or ("cuda:0" if device.type == "cuda" else "cpu")
            au_estimator = LibreFaceAUEstimator(
                device=libreface_device,
                temp_dir=Path(args.libreface_temp_dir or (output_dir / "libreface_tmp")),
                weights_dir=Path(args.libreface_weights_dir).expanduser().resolve()
                if args.libreface_weights_dir
                else None,
            )

    writer = maybe_make_writer(args, output_dir)
    image_log_state = {"count": 0}

    prompt_manifest = output_dir / "prompts_used.txt"
    prompt_manifest.write_text("\n".join(prompts) + "\n", encoding="utf-8")

    summary: Dict[str, Any] = {
        "checkpoint_dir": str(checkpoint_dir),
        "pretrained_model_name_or_path": args.pretrained_model_name_or_path,
        "num_prompts": len(prompts),
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "au_scale": args.au_scale,
        "au_metric_definitions": {
            "au_mse": "mean((predicted_aus - target_aus)^2) over 12 AU dimensions",
            "au_l2": "L2 distance ||predicted_aus - target_aus||_2 per sample; summary reports the sample mean",
        },
        "identity_metric_definitions": {
            "clip_i": "CLIP image-image cosine similarity between the neutral image and the AU-conditioned image",
            "arcface_cosine": "ArcFace identity cosine similarity between the neutral image and the AU-conditioned image",
        },
    }

    print(f"Loaded {len(prompts)} prompts.")
    if "individual" in args.eval_modes:
        print(f"Individual evaluation: {len(AU_IDS)} AUs x {len(args.individual_intensities)} intensities x {len(prompts)} prompts = {len(AU_IDS) * len(args.individual_intensities) * len(prompts)} images")
    if "combination" in args.eval_modes:
        print(f"Combination evaluation: {args.num_combination_conditions} conditions x {len(prompts)} prompts = {args.num_combination_conditions * len(prompts)} images")
    print(f"Output dir: {output_dir}")

    if "individual" in args.eval_modes:
        individual_conditions = build_individual_conditions(args.individual_intensities)
        individual_records = evaluate_mode(
            mode_name="individual",
            prompts=prompts,
            conditions=individual_conditions,
            pipeline=pipeline,
            args=args,
            clip_metric=clip_metric,
            arcface_metric=arcface_metric,
            au_estimator=au_estimator,
            writer=writer,
            image_log_state=image_log_state,
            output_dir=output_dir,
        )
        save_records(individual_records, output_dir / "individual_results.csv")
        summary["individual"] = {
            "num_samples": len(individual_records),
            "au_mse_mean": mean_or_none([record["au_mse"] for record in individual_records]),
            "au_l2_mean": mean_or_none([record["au_l2"] for record in individual_records]),
            "clip_i_mean": mean_or_none([record["clip_i"] for record in individual_records]),
            "arcface_cosine_mean": mean_or_none([record["arcface_cosine"] for record in individual_records]),
        }

    if "combination" in args.eval_modes:
        combination_pool = build_combination_conditions(args)
        combination_conditions = [
            {
                "label": f"combo_{index:03d}_{slugify(json.dumps(condition, sort_keys=True), max_length=40)}",
                "aus": condition,
            }
            for index, condition in enumerate(combination_pool)
        ]
        combination_records = evaluate_mode(
            mode_name="combination",
            prompts=prompts,
            conditions=combination_conditions,
            pipeline=pipeline,
            args=args,
            clip_metric=clip_metric,
            arcface_metric=arcface_metric,
            au_estimator=au_estimator,
            writer=writer,
            image_log_state=image_log_state,
            output_dir=output_dir,
        )
        save_records(combination_records, output_dir / "combination_results.csv")
        summary["combination"] = {
            "num_samples": len(combination_records),
            "au_mse_mean": mean_or_none([record["au_mse"] for record in combination_records]),
            "au_l2_mean": mean_or_none([record["au_l2"] for record in combination_records]),
            "clip_i_mean": mean_or_none([record["clip_i"] for record in combination_records]),
            "arcface_cosine_mean": mean_or_none([record["arcface_cosine"] for record in combination_records]),
        }

    if writer is not None:
        if "individual" in summary:
            if summary["individual"]["au_mse_mean"] is not None:
                writer.add_scalar("metrics/individual_au_mse_mean", summary["individual"]["au_mse_mean"], 0)
            if summary["individual"]["au_l2_mean"] is not None:
                writer.add_scalar("metrics/individual_au_l2_mean", summary["individual"]["au_l2_mean"], 0)
            if summary["individual"]["clip_i_mean"] is not None:
                writer.add_scalar("metrics/individual_clip_i_mean", summary["individual"]["clip_i_mean"], 0)
            if summary["individual"]["arcface_cosine_mean"] is not None:
                writer.add_scalar("metrics/individual_arcface_cosine_mean", summary["individual"]["arcface_cosine_mean"], 0)
        if "combination" in summary:
            if summary["combination"]["au_mse_mean"] is not None:
                writer.add_scalar("metrics/combination_au_mse_mean", summary["combination"]["au_mse_mean"], 0)
            if summary["combination"]["au_l2_mean"] is not None:
                writer.add_scalar("metrics/combination_au_l2_mean", summary["combination"]["au_l2_mean"], 0)
            if summary["combination"]["clip_i_mean"] is not None:
                writer.add_scalar("metrics/combination_clip_i_mean", summary["combination"]["clip_i_mean"], 0)
            if summary["combination"]["arcface_cosine_mean"] is not None:
                writer.add_scalar("metrics/combination_arcface_cosine_mean", summary["combination"]["arcface_cosine_mean"], 0)
        writer.flush()
        writer.close()

    if arcface_metric is not None:
        summary["arcface_metric_runtime"] = arcface_metric.get_stats()
    if au_estimator is not None:
        summary["au_metric_runtime"] = au_estimator.get_stats()

    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
