"""AGQA adaptation of the user-provided Qwen EgoSchema VideoAgent main.py.

The original JSON parser, generation settings, retrieval-description prompt,
confidence prompt, explicit Step 1/2/3 flow and fallback handling are retained.
Only dataset-dependent parts (answers, #C/#O, annotations, CLIP backend),
model initialization and non-invasive checkpoint/metrics support differ.
"""
import ast
import json
import logging
import os
import pickle
import random
import re
import string
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from utils_clip_agqa import frame_retrieval_seg_ego

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())

DATA_DIR = Path(os.environ.get("AGQA_DATA_DIR", "data/AGQA_balanced"))
LOCAL_QWEN = Path(__file__).resolve().parent / "models" / "Qwen2.5-3B-Instruct"
MODEL_PATH = os.environ.get(
    "QWEN_MODEL_PATH",
    str(LOCAL_QWEN) if LOCAL_QWEN.is_dir() else "Qwen/Qwen2.5-3B-Instruct",
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
MAX_NEW_TOKENS = int(os.environ.get("QWEN_MAX_NEW_TOKENS", "1024"))
IMPLEMENTATION = "agqa_original_qwen_3b"

# Lazy local loading avoids loading a second copy if notebook already has it.
tokenizer = None
qwen_model = None

def configure_model(model, tokenizer_obj=None, model_id=None, **kwargs):
    """Reuse existing model/tokenizer from notebook, no new download/weights.

    Accepts tokenizer=... keyword too for older notebook calls.
    """
    global qwen_model, tokenizer, MODEL_PATH
    tokenizer_obj = tokenizer_obj if tokenizer_obj is not None else kwargs.pop("tokenizer", None)
    if kwargs or tokenizer_obj is None:
        raise ValueError("Provide model and tokenizer")
    qwen_model = model.eval()
    tokenizer = tokenizer_obj
    if model_id is not None:
        MODEL_PATH = str(model_id)

def load_model(model_id=None):
    global qwen_model, tokenizer, MODEL_PATH
    if qwen_model is not None:
        return
    path = str(model_id or MODEL_PATH)
    local_only = Path(path).is_dir()
    print(f"Loading Qwen from {path}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=local_only)
    qwen_model = AutoModelForCausalLM.from_pretrained(
        path, dtype=DTYPE, local_files_only=local_only,
    ).to(DEVICE)
    qwen_model.eval()
    MODEL_PATH = path
    print("Qwen model loaded successfully")

def parse_json(text):
    if not isinstance(text, str):
        return None

    text = text.strip()

    # Parse complete JSON.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Parse complete Python dictionary.
    try:
        result = ast.literal_eval(text)
        if isinstance(result, (dict, list)):
            return result
    except (ValueError, SyntaxError):
        pass

    # Extract nested JSON from surrounding text.
    decoder = json.JSONDecoder()

    for match in re.finditer(r"[\{\[]", text):
        try:
            result, _ = decoder.raw_decode(
                text[match.start():]
            )

            if isinstance(result, (dict, list)):
                return result

        except json.JSONDecodeError:
            continue

    # Extract Python-style nested dictionaries.
    for start in re.finditer(r"[\{\[]", text):
        for end in reversed(
            list(re.finditer(r"[\}\]]", text))
        ):
            if end.start() <= start.start():
                continue

            candidate = text[start.start():end.end()]

            try:
                result = ast.literal_eval(candidate)

                if isinstance(result, (dict, list)):
                    return result

            except (ValueError, SyntaxError):
                continue

    logger.warning("No valid JSON found: %s", text)
    return None


def parse_text_find_answer(text):
    """AGQA counterpart of original parse_text_find_number (string not 0..4)."""
    item = parse_json(text)
    try:
        answer = str(item["final_answer"]).strip()
        if not answer or answer.lower() in {"none", "null"}:
            raise ValueError("Empty answer")
        return answer
    except Exception as e:
        logger.error(f"Answer Parsing Error: {e}")
        return None


def normalize_answer(answer):
    value = str(answer).lower().strip()
    value = value.translate(str.maketrans("", "", string.punctuation))
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def evaluate(label, prediction):
    return int(normalize_answer(label) == normalize_answer(prediction))


def parse_text_find_confidence(text):
    item = parse_json(text)
    try:
        match = int(item["confidence"])
        if match in range(1, 4):
            return match
        else:
            return random.randint(1, 3)
    except Exception as e:
        logger.error(f"Confidence Parsing Error: {e}")
        return 1


def get_llm_response(
    system_prompt, prompt, json_format=True, model=None
):
    if qwen_model is None:
        load_model(model)
    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {"role": "user", "content": prompt},
    ]

    logger.debug(messages)
    # Replace get from cache

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    ).to(next(qwen_model.parameters()).device)

    input_length = inputs["input_ids"].shape[1]

    generated_ids = qwen_model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    # Remove the input prompt from the generated sequence.
    response = tokenizer.decode(
        generated_ids[0, input_length:],
        skip_special_tokens=True
    ).strip()

    logger.debug(response)

    if json_format and parse_json(response) is None:
        logger.warning("Qwen returned invalid JSON")

    return response


def generate_final_answer(question, caption, num_frames):
    answer_format = {"final_answer": "xxx"}
    prompt = f"""
    Given a video that has {num_frames} frames, the frames are decoded at 1 fps. Given the following descriptions of the sampled frames in the video:
    {caption}
    Please answer the following question: 
    ``` 
    {question}
    ``` 
    Please think carefully and write the best short answer in Json format {answer_format}. Note that only one answer is returned for the question, and give only a concise answer word or phrase.
    """
    system_prompt = "You are a helpful assistant designed to output JSON."
    response = get_llm_response(system_prompt, prompt, json_format=True)
    return response



def generate_description_step(question, caption, num_frames, segment_des):
    formatted_description = {
        "frame_descriptions": [
            {"segment_id": "1", "duration": "xxx - xxx", "description": "frame of xxx"},
            {"segment_id": "2", "duration": "xxx - xxx", "description": "frame of xxx"},
            {"segment_id": "3", "duration": "xxx - xxx", "description": "frame of xxx"},
        ]
    }
    prompt = f"""
    Given a video that has {num_frames} frames, the frames are decoded at 1 fps. Given the following descriptions of sampled frames in the video:
    {caption}
    To answer the following question: 
    ``` 
    {question}
    ``` 
    However, the information in the initial frames is not suffient.
    Objective:
    Our goal is to identify additional frames that contain crucial information necessary for answering the question. These frames should not only address the query directly but should also complement the insights gleaned from the descriptions of the initial frames.
    To achieve this, we will:
    1. Divide the video into segments based on the intervals between the initial frames as, candiate segments: {segment_des}
    2. Determine which segments are likely to contain frames that are most relevant to the question. These frames should capture key visual elements, such as objects, humans, interactions, actions, and scenes, that are supportive to answer the question.
    For each frame identified as potentially relevant, provide a concise description focusing on essential visual elements. Use a single sentence per frame. If the specifics of a segment's visual content are uncertain based on the current information, use placeholders for specific actions or objects, but ensure the description still conveys the segment's relevance to the query.
    Select multiple frames from one segment if necessary to gather comprehensive insights. 
    Return the descriptions and the segment id in JSON format, note "segment_id" must be smaller than {len(segment_des) + 1}, "duration" should be the same as candiate segments:
    ```
    {formatted_description}
    ```
    """
    system_prompt = "You are a helpful assistant designed to output JSON."
    response = get_llm_response(system_prompt, prompt, json_format=True)
    return response



def self_eval(previous_prompt, answer):
    confidence_format = {"confidence": "xxx"}
    prompt = f"""Please assess the confidence level in the decision-making process.
    The provided information is as as follows,
    {previous_prompt}
    The decision making process is as follows,
    {answer}
    Criteria for Evaluation:
    Insufficient Information (Confidence Level: 1): If information is too lacking for a reasonable conclusion.
    Partial Information (Confidence Level: 2): If information partially supports an informed guess.
    Sufficient Information (Confidence Level: 3): If information fully supports a well-informed decision.
    Assessment Focus:
    Evaluate based on the relevance, completeness, and clarity of the provided information in relation to the decision-making context.
    Please generate the confidence with JSON format {confidence_format}
    """
    system_prompt = "You are a helpful assistant designed to output JSON."
    response = get_llm_response(system_prompt, prompt, json_format=True)
    return response



def ask_gpt_caption(question, caption, num_frames):
    answer_format = {"final_answer": "xxx"}
    prompt = f"""
    Given a video that has {num_frames} frames, the frames are decoded at 1 fps. Given the following descriptions of five uniformly sampled frames in the video:
    {caption}
    Please answer the following question: 
    ``` 
    {question}
    ``` 
    Please think step-by-step and write the best short answer in Json format {answer_format}. Note that only one short answer is returned for the question.
    """
    system_prompt = "You are a helpful assistant."
    response = get_llm_response(system_prompt, prompt, json_format=False)
    return prompt, response



def ask_gpt_caption_step(question, caption, num_frames):
    answer_format = {"final_answer": "xxx"}
    prompt = f"""
    Given a video that has {num_frames} frames, the frames are decoded at 1 fps. Given the following descriptions of the sampled frames in the video:
    {caption}
    Please answer the following question: 
    ``` 
    {question}
    ``` 
    Please think step-by-step and write the best short answer in Json format {answer_format}. Note that only one short answer is returned for the question.
    """
    system_prompt = "You are a helpful assistant."
    response = get_llm_response(system_prompt, prompt, json_format=False)
    return prompt, response



def read_caption(captions, sample_idx):
    video_caption = {}
    for idx in sample_idx:
        video_caption[f"frame {idx}"] = captions[idx - 1]
    return video_caption


def run_one_question(question_id, ann, caps, forced_retrieval=False):
    question = ann["question"]
    video_id = str(ann["video_id"])
    label = str(ann["answer"])
    num_frames = len(caps)
    if num_frames < 1:
        raise ValueError(f"No captions for {video_id}")

    ### Step 1 ### (same as original, question is free-form instead of MCQ)
    sample_idx = np.linspace(1, num_frames, num=min(5, num_frames), dtype=int).tolist()
    sample_idx = sorted(set(sample_idx))
    initial_frame_count = len(sample_idx)
    sampled_caps = read_caption(caps, sample_idx)
    previous_prompt, answer_str = ask_gpt_caption(question, sampled_caps, num_frames)
    answer = parse_text_find_answer(answer_str)
    confidence_str = self_eval(previous_prompt, answer_str)
    confidence = parse_text_find_confidence(confidence_str)
    initial_confidence = confidence

    retrieval_attempts = 0
    retrieval_rounds = 0
    retrieval_errors = []

    ### Step 2 ###
    if confidence < 3 or forced_retrieval:
        retrieval_attempts += 1
        try:
            segment_des = {
                i + 1: f"{sample_idx[i]}-{sample_idx[i + 1]}"
                for i in range(len(sample_idx) - 1)
            }
            candidate_descriptions = generate_description_step(
                question, sampled_caps, num_frames, segment_des,
            )
            parsed_candidate_descriptions = parse_json(candidate_descriptions)
            frame_idx = frame_retrieval_seg_ego(
                parsed_candidate_descriptions["frame_descriptions"], video_id, sample_idx,
            )
            logger.info(f"Step 2: {frame_idx}")
            old_length = len(sample_idx)
            sample_idx += frame_idx
            sample_idx = sorted(list(set(sample_idx)))
            if len(sample_idx) > old_length:
                retrieval_rounds += 1

            sampled_caps = read_caption(caps, sample_idx)
            previous_prompt, answer_str = ask_gpt_caption_step(
                question, sampled_caps, num_frames,
            )
            new_answer = parse_text_find_answer(answer_str)
            if new_answer is not None:
                answer = new_answer
            confidence_str = self_eval(previous_prompt, answer_str)
            confidence = parse_text_find_confidence(confidence_str)
        except Exception as e:
            logger.error(f"Step 2 Error: {e}")
            print(f"[Step 2] Retrieval failed: {e}", flush=True)
            retrieval_errors.append(f"step2: {e}")
            answer_str = generate_final_answer(question, sampled_caps, num_frames)
            new_answer = parse_text_find_answer(answer_str)
            if new_answer is not None:
                answer = new_answer

    ### Step 3 ###
    if confidence < 3 or forced_retrieval:
        print("step3")
        retrieval_attempts += 1
        try:
            segment_des = {
                i + 1: f"{sample_idx[i]}-{sample_idx[i + 1]}"
                for i in range(len(sample_idx) - 1)
            }
            candidate_descriptions = generate_description_step(
                question, sampled_caps, num_frames, segment_des,
            )
            parsed_candidate_descriptions = parse_json(candidate_descriptions)
            frame_idx = frame_retrieval_seg_ego(
                parsed_candidate_descriptions["frame_descriptions"], video_id, sample_idx,
            )
            logger.info(f"Step 3: {frame_idx}")
            old_length = len(sample_idx)
            sample_idx += frame_idx
            sample_idx = sorted(list(set(sample_idx)))
            if len(sample_idx) > old_length:
                retrieval_rounds += 1
            sampled_caps = read_caption(caps, sample_idx)
            answer_str = generate_final_answer(question, sampled_caps, num_frames)
            new_answer = parse_text_find_answer(answer_str)
            if new_answer is not None:
                answer = new_answer
        except Exception as e:
            logger.error(f"Step 3 Error: {e}")
            print(f"[Step 3] Retrieval failed: {e}", flush=True)
            retrieval_errors.append(f"step3: {e}")
            answer_str = generate_final_answer(question, sampled_caps, num_frames)
            new_answer = parse_text_find_answer(answer_str)
            if new_answer is not None:
                answer = new_answer

    corr = evaluate(label, answer) if answer is not None else 0
    count_frame = len(sample_idx)
    additional_frames = count_frame - initial_frame_count
    return {
        "question_id": str(question_id), "video_id": video_id,
        "question": question, "answer": answer, "label": label,
        "corr": corr, "count_frame": count_frame, "sample_idx": sample_idx,
        "initial_confidence": initial_confidence, "confidence": confidence,
        "initial_frame_count": initial_frame_count,
        "retrieval_attempted": retrieval_attempts > 0,
        "retrieval_successful": additional_frames > 0,
        "retrieval_attempts": retrieval_attempts,
        "retrieval_rounds": retrieval_rounds,
        "additional_frames": additional_frames,
        "retrieval_errors": retrieval_errors,
        "retrieval_mode": "forced" if forced_retrieval else "adaptive",
        "implementation": IMPLEMENTATION,
        "structural": ann.get("structural"),
        "semantic": ann.get("semantic"), "steps": ann.get("steps"),
        "ans_type": ann.get("ans_type"), "indirect": ann.get("indirect"),
    }


def load_captions(path):
    path = Path(path)
    with open(path, "rb" if path.suffix == ".pkl" else "r") as f:
        data = pickle.load(f) if path.suffix == ".pkl" else json.load(f)
    if not isinstance(data, dict):
        raise TypeError("Captions must be video_id -> list")
    return data


def main(
    ann_path=DATA_DIR / "test_balanced.txt",
    caps_path=DATA_DIR / "agqa_captions.pkl",
    output_path=DATA_DIR / "results/agqa_predictions.json",
    video_ids_path=None,
    limit=None,
    forced_retrieval=False,
    retry_errors=True,
):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    with open(ann_path, "r", encoding="utf-8") as f:
        anns = json.load(f)
    all_caps = load_captions(caps_path)
    allowed = None
    if video_ids_path is not None:
        allowed = set(Path(video_ids_path).read_text().splitlines())
    qids = [
        str(qid) for qid, ann in anns.items()
        if str(ann.get("video_id")) in all_caps
        and (allowed is None or str(ann.get("video_id")) in allowed)
    ]
    if limit is not None:
        qids = qids[:limit]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logs = json.loads(output_path.read_text()) if output_path.exists() else {}
    completed_qids = [
        qid for qid in qids
        if qid in logs and "corr" in logs[qid]
    ]

    failed_qids = [
        qid for qid in qids
        if qid in logs and "error" in logs[qid]
        and "corr" not in logs[qid]
    ]

    remaining = len(qids) - len(completed_qids)

    print(f"Total questions: {len(qids)}")
    print(f"Already completed: {len(completed_qids)}")
    print(f"Previous errors: {len(failed_qids)}")
    print(f"Remaining: {remaining}")
    mode = "forced" if forced_retrieval else "adaptive"
    print(f"Selected {len(qids)} questions from {len(set(anns[q]['video_id'] for q in qids))} unique videos")
    print(f"Mode: {mode}")

    for i, qid in enumerate(qids, start=1):
        # Skip questions that have already been successfully evaluated
        if qid in logs and "corr" in logs[qid]:
            continue

        # Optionally skip previously failed questions too
        if qid in logs and not retry_errors:
            continue
        ann = anns[qid]
        video_id = str(ann["video_id"])
        try:
            if qwen_model is None:
                load_model()
            result = run_one_question(qid, ann, all_caps[video_id], forced_retrieval)
            logger.info(
                "[%d/%d] %s prediction=%r label=%r frames=%d",
                i, len(qids), qid, result["answer"], result["label"], result["count_frame"],
            )
        except Exception as e:
            logger.exception("Question %s failed", qid)
            result = {"question_id": qid, "video_id": video_id,
                      "label": ann.get("answer"), "error": str(e),
                      "retrieval_mode": mode, "implementation": IMPLEMENTATION}
        logs[qid] = result
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp.write_text(json.dumps(logs, ensure_ascii=False, indent=2))
        os.replace(tmp, output_path)

    successful = [logs[qid] for qid in qids if qid in logs and "corr" in logs[qid]
                  and logs[qid].get("implementation") == IMPLEMENTATION
                  and logs[qid].get("retrieval_mode") == mode]
    if successful:
        n = len(successful)
        print(f"Accuracy: {sum(r['corr'] for r in successful)/n:.4f}")
        print(f"Mean frames: {sum(r['count_frame'] for r in successful)/n:.2f}")
        n_attempted = sum(r['retrieval_attempted'] for r in successful)
        n_success = sum(r['retrieval_successful'] for r in successful)
        print(f"Retrieval attempted: {n_attempted}/{n} ({n_attempted/n:.1%})")
        print(f"Additional frames retrieved: {n_success}/{n} ({n_success/n:.1%})")
        print(f"Mean additional frames: {sum(r['additional_frames'] for r in successful)/n:.2f}")
        print(f"Retrieval stage errors: {sum(len(r['retrieval_errors']) for r in successful)}")
    print(f"Completed: {len(successful)}/{len(qids)}")
    print(f"Results saved to {output_path}")
    return logs


if __name__ == "__main__":
    main()
