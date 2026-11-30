import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
CONDITION = "<|quad_end|><|object_ref_end|>"

class HRMText():
    def __init__(self, model_name: str, device: str):
        self.model, self.tokenizer = self.load_model_HRM_Text(name=model_name, device=device)
        self.embedding = self.model.get_input_embeddings() 
        self.end_token = "<|im_end|>"
        self.use_tti = True

    @staticmethod
    def load_model_HRM_Text(name: str, device: str):
        tokenizer = AutoTokenizer.from_pretrained(name)
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(name).to(device)
        return model, tokenizer

    def embed(self, prompt: dict):
        raw_text = prompt["content"]
        prompt_text = f"<|im_start|>{CONDITION}{raw_text}<|im_end|>"
        tokens = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        return self.embedding(tokens["input_ids"])


    def generate_and_decode(self, input_embeddings: torch.Tensor, max_new_tokens: int = 256) -> str:
        attention_mask = torch.ones(input_embeddings.shape[0:2], dtype=torch.long, device=self.model.device)
        end_id = self.tokenizer.convert_tokens_to_ids(self.end_token)
        token_type_ids = torch.ones_like(attention_mask)

        with torch.no_grad():
                    outputs = self.model.generate(
                        inputs_embeds=input_embeddings,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                        eos_token_id=[end_id, self.tokenizer.eos_token_id],
                        max_new_tokens=max_new_tokens)
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return text

    def prompt_ids(self, p: str) -> tuple[list[int], int]:
            head = self.tokenizer(f"<|im_start|>{CONDITION}").input_ids
            prompt = self.tokenizer(f"{p}<|im_end|>", add_special_tokens=False).input_ids
            return head + prompt, len(head)
             