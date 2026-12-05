"""A one-token Qwen relevance scorer with three interchangeable output heads."""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = "Decide whether the aerospace document is relevant to the search question. Answer with a single word: yes or no."
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
ALPHAS = (0., .25, .5, .75, 1.)


class Scorer:
    def __init__(self, model_path, max_tokens=256):
        if not torch.cuda.is_available():
            raise RuntimeError("This published experiment requires a CUDA GPU")
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
                        dtype=torch.float32, attn_implementation="sdpa").eval().to("cuda")
        self.max_tokens = max_tokens
        self.suffix = self.encode(SUFFIX)
        head = self.model.get_output_embeddings()
        if head.bias is not None:
            raise ValueError("The fixed Qwen scorer assumes an unbiased output projection")
        self.ids = {}
        for text in ("yes", "no", "Yes", "No"):
            ids = self.encode(text)
            if len(ids) != 1 or self.tok.decode(ids) != text:
                raise ValueError(f"Verbalizer must be an exact single token: {text!r}, {ids}")
            self.ids[text] = ids[0]
        weights = head.weight.detach()
        self.lower = (weights[self.ids["yes"]] - weights[self.ids["no"]]).contiguous()
        self.upper = (weights[self.ids["Yes"]] - weights[self.ids["No"]]).contiguous()
        self.weight = {a: ((1-a)*self.lower + a*self.upper).contiguous() for a in ALPHAS}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def batch(self, query, docs):
        prefix = self.encode("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\nQuestion: " +
                             query + "\nDocument:\n")
        budget = self.max_tokens - len(prefix) - len(self.suffix)
        if budget < 1:
            raise ValueError("Query too long for fixed input budget, cannot preserve the complete question")
        sequences, cuts = [], 0
        for doc in docs:
            body = self.encode("Title: " + doc["title"] + "\nAbstract: " + doc["text"])
            cuts += int(len(body)>budget)
            sequences.append(prefix + body[:budget] + self.suffix)
        lengths = [len(row) for row in sequences]
        n = max(lengths)
        tokens = torch.tensor([s + [self.tok.pad_token_id]*(n-len(s)) for s in sequences],
                              dtype=torch.long,device="cuda")
        mask = torch.tensor([[1]*k+[0]*(n-k) for k in lengths],dtype=torch.long,device="cuda")
        return (tokens, mask, torch.arange(len(docs),device="cuda"),
                torch.tensor(lengths,device="cuda")-1), lengths, cuts

    def hidden(self, batch):
        ids, mask, rows, ends = batch
        sequence = self.model.model(input_ids=ids, attention_mask=mask, use_cache=False,
                                    return_dict=True).last_hidden_state
        return sequence[rows,ends]

    def head(self, h, kind, alpha=0.):
        if kind == "A":
            z = self.model.get_output_embeddings()(h)
            return z[:,self.ids["yes"]] - z[:,self.ids["no"]]
        if kind == "B":
            return torch.mv(h, self.lower)
        return torch.mv(h, self.weight[alpha])

    def ranked(self, h, docids, kind, alpha):
        ranked = torch.argsort(self.head(h,kind,alpha),descending=True,stable=True).cpu().tolist()
        return tuple(docids[i] for i in ranked)
