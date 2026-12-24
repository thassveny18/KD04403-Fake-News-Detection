"""Gradio demo: DistilBERT (M1) vs Qwen2.5-7B (M4 with QLoRA adapter, or M2 prompting).

The same claim goes to both models; each answer is shown with its response
time, so the speed/accuracy trade-off is visible live.
"""
import time

import gradio as gr
import torch
from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification,
                          AutoTokenizer, BitsAndBytesConfig)

from src.evaluate import INVALID
from src.labels import LABELS_2
from src.preprocess import clean_text

# Member C owns the prompt template and parser in src/prompts.py, so the demo
# uses exactly the prompt from the experiments. Until that file is on main,
# a simple temporary version is used.
try:
    from src.prompts import build_messages, parse_label
except ImportError:
    def build_messages(statement, task="binary"):
        return [
            {"role": "system", "content":
                "You are a fact-checking assistant. Rate the political claim as FAKE "
                "(pants-fire, false or barely-true) or REAL (half-true, mostly-true or true). "
                "Answer with one word: FAKE or REAL."},
            {"role": "user", "content": f"Claim: {statement}"},
        ]

    def parse_label(text, task="binary"):
        t = text.strip().upper()
        if t.startswith("FAKE") or ("FAKE" in t and "REAL" not in t):
            return 0
        if t.startswith("REAL") or ("REAL" in t and "FAKE" not in t):
            return 1
        return INVALID

DISCLAIMER = ("This tool supports human fact-checkers. It does not decide what is true. "
              "The models learned from PolitiFact ratings of US political claims (2007 to 2016) "
              "and can be wrong, especially on other topics, countries or time periods.")


class DemoModels:
    """Loads both models once, when the app starts."""

    def __init__(self, m1_dir, llm_name="Qwen/Qwen2.5-7B-Instruct", adapter_dir=None, max_len=128):
        self.max_len = max_len

        # M1: DistilBERT
        self.m1_tok = AutoTokenizer.from_pretrained(m1_dir)
        self.m1 = AutoModelForSequenceClassification.from_pretrained(m1_dir).to("cuda").eval()

        # LLM: Qwen 4-bit, plus the QLoRA adapter if one is given
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=True)
        self.llm_tok = AutoTokenizer.from_pretrained(llm_name)
        self.llm = AutoModelForCausalLM.from_pretrained(llm_name, quantization_config=bnb,
                                                        device_map="auto")
        if adapter_dir:
            from peft import PeftModel
            self.llm = PeftModel.from_pretrained(self.llm, adapter_dir)
            self.llm_label = "M4: Qwen2.5-7B + QLoRA"
        else:
            self.llm_label = "M2: Qwen2.5-7B, prompted"
        self.llm.eval()

        # Warm up both models so the first real click shows true speed.
        # Must stay at the END: both models have to be loaded first.
        self.check_m1("Warm-up claim.")
        self.check_llm("Warm-up claim.")

    @torch.inference_mode()
    def check_m1(self, text):
        start = time.perf_counter()
        enc = self.m1_tok(text, truncation=True, max_length=self.max_len,
                          return_tensors="pt").to("cuda")
        probs = torch.softmax(self.m1(**enc).logits, dim=-1)[0]
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        label = int(probs.argmax())
        return label, float(probs[label]), ms

    @torch.inference_mode()
    def check_llm(self, text):
        start = time.perf_counter()
        prompt = self.llm_tok.apply_chat_template(build_messages(text, task="binary"),
                                                  tokenize=False, add_generation_prompt=True)
        inputs = self.llm_tok(prompt, return_tensors="pt").to(self.llm.device)
        out = self.llm.generate(**inputs, max_new_tokens=10, do_sample=False,
                                pad_token_id=self.llm_tok.eos_token_id)
        raw = self.llm_tok.decode(out[0, inputs["input_ids"].shape[1]:],
                                  skip_special_tokens=True).strip()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        return parse_label(raw, task="binary"), raw, ms


def build_demo(models, examples, gold_lookup=None):
    """Build the Gradio page.

    examples:    list of claim strings shown as clickable examples
    gold_lookup: {lowercased cleaned claim: (6-class label name, binary label id)}
                 built from the TEST SET. It is only displayed after both models
                 answer, and is never passed to the models.
    """
    gold_lookup = gold_lookup or {}

    def verdict(pred, gold):
        """'Correct' / 'Wrong' line, only when the true rating is known."""
        if gold is None:
            return ""
        return "\n\n**Correct**" if pred == gold else "\n\n**Wrong**"

    def run(claim):
        claim = clean_text(claim)   # same cleaning as in the experiments
        if not claim:
            return "Enter a claim first.", "", ""

        label, conf, t1 = models.check_m1(claim)
        pred, raw, t2 = models.check_llm(claim)

        # True rating: only for claims found in the test set
        match = gold_lookup.get(claim.lower())
        if match:
            six_label, gold = match
            gold_md = (f"### PolitiFact rating\n"
                       f"**{six_label}**, which counts as **{LABELS_2[gold]}**")
        else:
            gold = None
            gold_md = ("### PolitiFact rating\n"
                       "Not in the test set, so there is no rating to compare against.")

        m1_md = (f"### M1: DistilBERT\n"
                 f"**{LABELS_2[label]}** ({conf:.0%} confident)\n\n"
                 f"Response time: {t1:.0f} ms"
                 f"{verdict(label, gold)}")

        llm_answer = LABELS_2[pred] if pred != INVALID else "Could not read the answer"
        llm_md = (f"### {models.llm_label}\n"
                  f"**{llm_answer}**\n\n"
                  f"Model output: `{raw}`\n\n"
                  f"Response time: {t2:.0f} ms"
                  f"{verdict(pred, gold)}")
        return gold_md, m1_md, llm_md

    with gr.Blocks(title="Political claim checker") as demo:
        gr.Markdown("# Political claim checker: a small model vs a large model")
        gr.Markdown(DISCLAIMER)
        claim = gr.Textbox(label="Claim", lines=3,
                           placeholder="Paste a short political claim...")
        button = gr.Button("Check", variant="primary")
        with gr.Row():
            out_m1 = gr.Markdown()
            out_llm = gr.Markdown()
        out_gold = gr.Markdown()   # shown under both answers
        gr.Examples(examples=[[e] for e in examples], inputs=claim)
        button.click(run, inputs=claim, outputs=[out_gold, out_m1, out_llm])
    return demo
