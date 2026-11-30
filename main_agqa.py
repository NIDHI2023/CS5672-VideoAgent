"""VideoAgent-style open-answer evaluation on AGQA 2.0 Balanced, using local Qwen.

Expected inputs under data/ (override paths via main() arguments):
  test_balanced.txt              AGQA JSON dictionary: question ID -> annotation
  agqa_captions.pkl              dict[video_id] -> list[str], frames sampled at 1 fps
  agqa_clip_features.pkl         dict[video_id] -> ndarray[num_frames, 512]
  agqa_1000_video_ids.txt        optional allowlist (one video ID per line)

For full retrieval, call utils_clip_agqa.configure_clip(clip_model, tokenizer)
from Colab before main(). Both confidence-guided and forced modes use CLIP.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
import string
import threading
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LOGGER = logging.getLogger(__name__)
if not LOGGER.handlers:
    LOGGER.addHandler(logging.StreamHandler())
LOGGER.setLevel(logging.INFO)

DEFAULT_DATA_DIR = Path(os.getenv("AGQA_DATA_DIR", "data"))
DEFAULT_MODEL_ID = os.getenv("QWEN_MODEL", "/pscratch/sd/n/ns848/CS5672-VideoAgent/models/Qwen2.5-3B-Instruct")
MAX_NEW_TOKENS = int(os.getenv("QWEN_MAX_NEW_TOKENS", "256"))

_llm = None
_tokenizer = None
_model_id = None
_generation_lock = threading.Lock()
_response_cache = {}


def configure_model(model, tokenizer, model_id=DEFAULT_MODEL_ID):
    """Supply an already-loaded Qwen model, e.g. from a Colab notebook."""
    global _llm, _tokenizer, _model_id
    _llm, _tokenizer, _model_id = model.eval(), tokenizer, str(model_id)


def load_model(model_id=DEFAULT_MODEL_ID):
    global _llm, _tokenizer, _model_id
    if _llm is not None:
        if str(model_id) != _model_id:
            raise ValueError(f"Configured model {_model_id} != requested {model_id}")
        return
    _tokenizer = AutoTokenizer.from_pretrained(model_id)
    _llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    ).eval()
    _model_id = str(model_id)


def parse_json(text):
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        raise ValueError(f"Expected JSON string, got {type(text)}")
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    raise ValueError(f"No JSON object in Qwen output: {text[:200]!r}")


def get_llm_response(system_prompt, prompt, json_format=True, model=DEFAULT_MODEL_ID):
    """Generate with local Qwen; return a JSON string as in the original script."""
    cache_key = json.dumps([str(model), system_prompt, prompt, json_format, MAX_NEW_TOKENS], ensure_ascii=False)
    if cache_key in _response_cache:
        return _response_cache[cache_key]
    if _llm is None:
        load_model(model)
    elif _model_id != str(model):
        raise ValueError(f"Configured {_model_id}, requested {model}")

    last_error = None
    with _generation_lock:
        for attempt in range(3):
            user_prompt = prompt if attempt == 0 else prompt + "\nRespond with ONLY one valid JSON object. No markdown or commentary."
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            encoded = _tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            encoded = {key: value.to(_llm.device) for key, value in encoded.items()}
            try:
                with torch.inference_mode():
                    generated = _llm.generate(
                        **encoded,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,
                        pad_token_id=_tokenizer.eos_token_id,
                    )
                response = _tokenizer.decode(
                    generated[0, encoded["input_ids"].shape[-1]:],
                    skip_special_tokens=True,
                ).strip()
                if not response:
                    raise ValueError("Empty Qwen response")
                if json_format:
                    response = json.dumps(parse_json(response), ensure_ascii=False)
                _response_cache[cache_key] = response
                return response
            except ValueError as exc:
                last_error = exc
                LOGGER.warning("Invalid Qwen response, attempt %d: %s", attempt + 1, exc)
    raise RuntimeError("Qwen failed to produce valid JSON") from last_error


def parse_text_find_answer(text):
    value = parse_json(text).get("final_answer")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid short answer: {text!r}")
    return value.strip()


def parse_text_find_confidence(text):
    value = int(parse_json(text)["confidence"])
    if value not in (1, 2, 3):
        raise ValueError(f"Confidence must be 1, 2, or 3; got {value}")
    return value


def normalize_answer(answer):
    value = str(answer).lower().strip()
    value = value.translate(str.maketrans("", "", string.punctuation))
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def evaluate(ground_truth, prediction):
    return int(normalize_answer(ground_truth) == normalize_answer(prediction))


def read_caption(captions, sample_idx):
    """Use original VideoAgent one-based frame indexing."""
    return {f"frame {i}": captions[i - 1] for i in sample_idx}


def answer_prompt(question, captions, num_frames, initial=False):
    source = "initially sampled" if initial else "available"
    return f"""A video contains {num_frames} temporally ordered frames sampled at 1 fps.
Given the following descriptions of {source} frames:
{json.dumps(captions, ensure_ascii=False, indent=2)}

Answer the question using the provided visual evidence.
Question: {question}

Answer with the shortest accurate word or short phrase, without explanations.
If information is insufficient, make your best evidence-supported prediction.
Return valid JSON: {{"final_answer": "short answer"}}"""


def ask_gpt_caption(question, captions, num_frames):
    prompt = answer_prompt(question, captions, num_frames, initial=True)
    return prompt, get_llm_response("You are a video question-answering assistant. Output JSON only.", prompt)


def ask_gpt_caption_step(question, captions, num_frames):
    prompt = answer_prompt(question, captions, num_frames)
    return prompt, get_llm_response("You are a video question-answering assistant. Output JSON only.", prompt)


def generate_final_answer(question, captions, num_frames):
    return get_llm_response(
        "You are a video question-answering assistant. Output JSON only.",
        answer_prompt(question, captions, num_frames),
    )


def self_eval(previous_prompt, answer):
    prompt = f"""Assess whether the visible frame descriptions sufficiently support the answer.
Only use information in this prompt; do not assume unobserved video content.
Question and available evidence:
{previous_prompt}

Model's proposed answer:
{answer}

Confidence levels:
1 = Insufficient visual evidence to make a reasonable conclusion.
2 = Partial evidence, some uncertainty remains.
3 = Sufficient evidence for a well-supported answer.

Return JSON: {{"confidence": 1}}
Replace 1 with your chosen integer (1, 2, or 3)."""
    return get_llm_response("You are a helpful assistant designed to output JSON.", prompt)


def generate_description_step(question, captions, num_frames, segments):
    prompt = f"""A video has {num_frames} time-ordered frames sampled at 1 fps.
The currently observed captions are:
{json.dumps(captions, ensure_ascii=False, indent=2)}

Question: {question}

Identify unobserved frames that may help answer the question.
Candidate intervals (segment IDs and exact durations):
{json.dumps(segments, indent=2)}

For each useful interval, propose a concise hypothetical visual description for
CLIP text-to-image retrieval. Do not claim you observed these hypothetical events.
Use only the provided segment IDs and copy the corresponding duration exactly.
Return JSON shaped like:
{{"frame_descriptions": [{{"segment_id": "1", "duration": "1-4", "description": "a person opening a door"}}]}}
The example segment is illustrative; only use actual candidate intervals."""
    return get_llm_response("You are a helpful assistant designed to output JSON.", prompt)


def get_retrieval_segments(sample_idx):
    return {
        i + 1: f"{sample_idx[i]}-{sample_idx[i + 1]}"
        for i in range(len(sample_idx) - 1)
        if sample_idx[i + 1] - sample_idx[i] > 1
    }


def retrieve_more_frames(question, video_id, caps, sample_idx):
    segments = get_retrieval_segments(sample_idx)
    if not segments:
        return sample_idx
    candidate = parse_json(generate_description_step(question, read_caption(caps, sample_idx), len(caps), segments))
    descs = candidate.get("frame_descriptions")
    if not isinstance(descs, list):
        raise ValueError("frame_descriptions must be a JSON list")
    validated = []
    for item in descs:
        if not isinstance(item, dict):
            continue
        try:
            seg_id = int(item.get("segment_id", -1))
        except (ValueError, TypeError):
            continue
        if (seg_id in segments
                and item.get("duration") == segments[seg_id]
                and isinstance(item.get("description"), str)
                and item["description"].strip()):
            validated.append(item)
    if not validated:
        LOGGER.info("No valid retrieval descriptions for %s", video_id)
        return sample_idx
    from utils_clip_agqa import frame_retrieval_seg_ego
    new_indices = frame_retrieval_seg_ego(validated, video_id, sample_idx)
    if not new_indices:
        return sample_idx
    new_indices = [int(i) for i in new_indices]
    if any(i < 1 or i > len(caps) for i in new_indices):
        raise ValueError(f"Invalid retrieved indices {new_indices} for {video_id}")
    return sorted(set(sample_idx).union(new_indices))


def run_one_question(question_id, ann, caps, forced_retrieval=False):
    """Answer a question with confidence-guided or forced retrieval (max 2 rounds)."""
    video_id = str(ann["video_id"])
    question = str(ann["question"])
    label = str(ann["answer"])
    if not isinstance(caps, list) or not caps:
        raise ValueError(f"Missing caption list for {video_id}")

    n = len(caps)
    sample_idx = sorted(set(np.linspace(1, n, num=min(5, n), dtype=int).tolist()))
    initial_frame_count = len(sample_idx)
    previous_prompt, answer_text = ask_gpt_caption(question, read_caption(caps, sample_idx), n)
    prediction = parse_text_find_answer(answer_text)

    # Keep self-evaluation in BOTH modes, so we can measure calibration and
    # compare forced retrieval against the confidence-guided decision.
    initial_confidence = parse_text_find_confidence(self_eval(previous_prompt, answer_text))
    confidence = initial_confidence
    retrieval_attempts = 0  # Calls to the frame retrieval procedure, including unsuccessful ones
    rounds = 0              # Successful rounds that actually added new frames

    for round_index in range(2):
        if not get_retrieval_segments(sample_idx):
            break
        if not forced_retrieval and confidence >= 3:
            break

        retrieval_attempts += 1
        expanded = retrieve_more_frames(question, video_id, caps, sample_idx)
        if expanded == sample_idx:
            LOGGER.info("No additional frames retrieved for question %s", question_id)
            break

        sample_idx = expanded
        rounds += 1
        observed = read_caption(caps, sample_idx)

        if round_index == 1:
            answer_text = generate_final_answer(question, observed, n)
        else:
            previous_prompt, answer_text = ask_gpt_caption_step(question, observed, n)
        prediction = parse_text_find_answer(answer_text)

        # Reevaluate after the first successful retrieval round in either mode.
        # Forced mode records confidence but never uses it as a stopping condition.
        if round_index == 0:
            confidence = parse_text_find_confidence(self_eval(previous_prompt, answer_text))

    additional_frames = len(sample_idx) - initial_frame_count
    return {
        "question_id": str(question_id),
        "video_id": video_id,
        "question": question,
        "answer": prediction,
        "label": label,
        "corr": evaluate(label, prediction),
        "count_frame": len(sample_idx),
        "initial_frame_count": initial_frame_count,
        "additional_frames": additional_frames,
        "retrieval_attempted": retrieval_attempts > 0,
        "retrieval_successful": additional_frames > 0,
        "retrieval_attempts": retrieval_attempts,
        "sample_idx": sample_idx,
        "retrieval_rounds": rounds,
        "initial_confidence": initial_confidence,
        "confidence": confidence,
        "retrieval_mode": "forced" if forced_retrieval else "adaptive",
        "steps": ann.get("steps"),
        "semantic": ann.get("semantic"),
        "structural": ann.get("structural"),
        "indirect": ann.get("indirect"),
        "ans_type": ann.get("ans_type"),
    }


def load_captions(path):
    path = Path(path)
    with open(path, "rb" if path.suffix.lower() == ".pkl" else "r") as f:
        data = pickle.load(f) if path.suffix.lower() == ".pkl" else json.load(f)
    if not isinstance(data, dict):
        raise TypeError("Captions file must be dict[video_id] -> list[str]")
    return data


def load_agqa_annotations(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Expected AGQA JSON mapping question_id -> annotation")
    return data


def main(
    ann_path=DEFAULT_DATA_DIR / "test_balanced.txt",
    caps_path=DEFAULT_DATA_DIR / "agqa_captions.pkl",
    output_path=DEFAULT_DATA_DIR / "agqa_qwen_predictions.json",
    video_ids_path=None,
    limit=None,
    forced_retrieval=False,
    retry_errors=True,
):
    """Run AGQA questions with available captions and either retrieval strategy.

    video_ids_path can point to agqa_1000_video_ids.txt, for example.
    limit bounds number of selected questions, not number of videos.
    """
    annotations = load_agqa_annotations(ann_path)
    captions = load_captions(caps_path)
    allowed_ids = None
    if video_ids_path is not None:
        allowed_ids = {line.strip() for line in Path(video_ids_path).read_text().splitlines() if line.strip()}

    # Filter before applying limit so missing-preprocessing questions don't consume it.
    selected = [
        (str(qid), ann) for qid, ann in annotations.items()
        if isinstance(ann, dict)
        and str(ann.get("video_id")) in captions
        and (allowed_ids is None or str(ann.get("video_id")) in allowed_ids)
    ]
    if limit is not None:
        selected = selected[:limit]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        results = json.loads(output_path.read_text(encoding="utf-8"))
    else:
        results = {}

    LOGGER.info("Selected %d questions from %d unique videos", len(selected), len({ann['video_id'] for _, ann in selected}))
    mode = "forced" if forced_retrieval else "adaptive"
    LOGGER.info("Mode: %s retrieval", mode)
    for i, (qid, ann) in enumerate(selected, 1):
        # Never reuse predictions generated under the other retrieval setting.
        # Old results without a retrieval_mode marker are recomputed.
        if qid in results and results[qid].get("retrieval_mode") == mode:
            if "corr" in results[qid] or not retry_errors:
                continue
        vid = str(ann["video_id"])
        try:
            result = run_one_question(qid, ann, captions[vid], forced_retrieval=forced_retrieval)
            LOGGER.info("[%d/%d] %s: prediction=%r, label=%r, frames=%d", i, len(selected), qid, result["answer"], result["label"], result["count_frame"])
        except Exception as exc:
            LOGGER.exception("Question %s failed", qid)
            result = {"question_id": qid, "video_id": vid, "error": str(exc), "label": ann.get("answer"), "retrieval_mode": mode}
        results[qid] = result
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, output_path)

    completed = [results[qid] for qid, _ in selected if qid in results]
    successes = [r for r in completed if "corr" in r]
    total = len(completed)
    accuracy = (sum(r["corr"] for r in successes) / len(successes)) if successes else float("nan")
    LOGGER.info("Saved %d/%d selected predictions (%d successful, %d errors)", total, len(selected), len(successes), total-len(successes))
    LOGGER.info("Accuracy on successfully evaluated questions: %.3f", accuracy)
    if successes:
        attempted = sum(bool(r.get("retrieval_attempted", False)) for r in successes)
        retrieved = sum(bool(r.get("retrieval_successful", False)) for r in successes)
        new_frames = sum(int(r.get("additional_frames", 0)) for r in successes)
        attempts = sum(int(r.get("retrieval_attempts", 0)) for r in successes)
        LOGGER.info(
            "Retrieval attempted: %d/%d questions (%.1f%%)",
            attempted, len(successes), 100 * attempted / len(successes),
        )
        LOGGER.info(
            "Retrieved additional frames: %d/%d questions (%.1f%%)",
            retrieved, len(successes), 100 * retrieved / len(successes),
        )
        LOGGER.info(
            "Mean additional frames/question: %.2f | mean frames/question: %.2f | "
            "retrieval attempts: %d",
            new_frames / len(successes),
            sum(r["count_frame"] for r in successes) / len(successes),
            attempts,
        )
    return results


if __name__ == "__main__":
    main()
