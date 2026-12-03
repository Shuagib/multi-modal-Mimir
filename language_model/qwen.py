import torch
from transformers import AutoTokenizer, AutoModelForCausalLM,AutoConfig

class Qwen():
    def __init__(self,model_name:str,device:str):
        self.model, self.tokenizer = self.load_model_Qwen(name=model_name, device=device)
        self.embedding = self.model.get_input_embeddings()
        self.end_token = "<|im_end|>"
        self.use_tti = False

    @staticmethod
    def load_model_Qwen(name:str,device:str):
        tokenizer = AutoTokenizer.from_pretrained(name)
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(name).to(device)
        return model,tokenizer

    def embed(self,prompt:dict):
        tokens = self.tokenizer.apply_chat_template(
            [prompt],
            add_generation_prompt=True,
            tokenize = True,
            return_dict = True,
            return_tensors = "pt"
        ). to(self.model.device)
        return self.embedding(tokens["input_ids"])
    
    def generate_and_decode(self,input_embeddings: torch.Tensor, max_new_tokens: int = 256) -> str:
        attention_mask = torch.ones(input_embeddings.shape[0:2], dtype= torch.long,device =self.model.device)
        #print(f"attention_mask : {attention_mask.shape}, \n token_type_ids {token_type_ids.shape}")

        with torch.no_grad():
            outputs = self.model.generate(
                inputs_embeds = input_embeddings,
                attention_mask = attention_mask,
                max_new_tokens = max_new_tokens)
            text = self.tokenizer.decode(outputs[0], skip_special_tokens = True)
            return text

    def prompt_ids(self, p: str) -> tuple[list[int], int]:
            def tok(s):
                 return self.tokenizer(s, add_special_tokens=False).input_ids
            head = tok("<|im_start|>user\n")
            #prompt = tok(f"{p}<|im_end|>\n<|im_start|>assistant\n")
            prompt = tok(f"{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")  # Qwen3: turn off thinking mode
            return head + prompt, len(head)
        



#Print Hidden dimension output and target weigths normalized
# name = "Qwen/Qwen2.5-1.5B-Instruct"
# print(AutoConfig.from_pretrained(name).hidden_size)
# m = AutoModelForCausalLM.from_pretrained(name)
# w = m.get_input_embeddings().weight.detach().float()
# target_rms = torch.sqrt(torch.mean(w**2)).item()
# print(f"target_rms: {target_rms:.6f}")
