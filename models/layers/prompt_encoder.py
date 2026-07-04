import torch
import torch.nn as nn
from typing import Dict, List, Optional


SENSOR_GROUPS = {
    "MOS": {
        "indices": list(range(0, 10)),
        "names": ["GM-502B", "TGS822", "TGS2600", "TGS2602", "TGS826", "TGS8669", "MS1100", "SP3S-AQ2", "MQ3", "MQ138"],
        "description": "metal-oxide-semiconductor gas sensors"
    },
    "Electrochemical": {
        "indices": list(range(10, 20)),
        "names": ["MP801", "MP901", "WSP2110", "MR516", "TGS4161", "ME4-H2S", "4S", "CH2O/M10", "4CH3SH-10", "4OXV"],
        "description": "electrochemical gas sensors"
    },
    "PID": {
        "indices": list(range(20, 22)),
        "names": ["ME4-C6H6", "PID-AH"],
        "description": "photoionization detectors"
    },
}


class SensorStatisticsCalculator(nn.Module):
    def __init__(self, sensor_groups: Optional[Dict] = None):
        super().__init__()
        self.sensor_groups = sensor_groups or SENSOR_GROUPS

    def forward(self, x: torch.Tensor):
        B, L, D = x.shape
        mean = x.mean(dim=1)
        std = x.std(dim=1)
        xmin = x.min(dim=1).values
        xmax = x.max(dim=1).values
        rng = xmax - xmin
        t = torch.arange(L, dtype=x.dtype, device=x.device)
        t_mean = t.mean()
        t_var = (t ** 2).mean() - t_mean ** 2
        tx_mean = (x * t.unsqueeze(0).unsqueeze(-1)).mean(dim=1)
        slope = (tx_mean - t_mean * mean) / (t_var + 1e-8)

        grouped = {}
        for group_name, group_info in self.sensor_groups.items():
            indices = group_info["indices"]
            grouped[group_name] = {
                "mean": mean[:, indices].mean(dim=1),
                "std": std[:, indices].mean(dim=1),
                "range": rng[:, indices].mean(dim=1),
                "slope": slope[:, indices].mean(dim=1),
            }
        return {"channel": {"mean": mean, "std": std, "min": xmin, "max": xmax, "range": rng, "slope": slope}, "group": grouped}


class StructuredPromptBuilder(nn.Module):
    def __init__(self):
        super().__init__()
        self.sensor_groups = SENSOR_GROUPS

    def build(self, clinical_data: dict, sensor_stats: dict, sample_idx: int = 0) -> str:
        ch = sensor_stats["channel"]
        grp = sensor_stats["group"]
        b = sample_idx

        parts = []
        parts.append("[System]\nYou are a senior pulmonologist with expertise in early lung cancer detection using multimodal diagnostic data, including clinical risk assessment, symptom evaluation, and electronic nose sensor signal analysis. Your task is to integrate these heterogeneous data sources to make a precise binary diagnostic decision.")
        parts.append("[Task]\nClassify lung cancer risk based on the following Clinical Information and Sensor Response. Provide a binary classification: 'Lung Cancer' or 'No Lung Cancer'.")

        age = clinical_data.get("年龄", "")
        gender = clinical_data.get("性别", "")
        smoking_raw = clinical_data.get("吸烟", "non-smoker")
        if smoking_raw == "从不吸烟者":
            smoking = "non-smoker"
        elif smoking_raw in ("严重吸烟", "严重吸烟者"):
            smoking = "heavy smoker"
        elif smoking_raw == "很久前轻度吸烟者":
            smoking = "former light smoker"
        else:
            smoking = str(smoking_raw)
        drinking = "yes" if clinical_data.get("饮酒", "否") == "是" else "no"

        clinical_parts = ["[Clinical Information]"]
        demo_parts = []
        if age:
            demo_parts.append(f"age {int(age)}" if isinstance(age, (int, float)) or str(age).isdigit() else f"age {age}")
        if gender:
            demo_parts.append(f"sex: {gender}")
        if demo_parts:
            clinical_parts.append(f"Demographics: {', '.join(demo_parts)}.")
        clinical_parts.append(f"Risk factors: smoking={smoking}, drinking={drinking}.")
        resp_map = [("咳嗽", "cough"), ("咳痰", "expectoration"), ("咯血", "hemoptysis"), ("胸痛", "chest pain"), ("胸闷", "chest tightness"), ("喘累", "dyspnea"), ("呼吸困难", "respiratory distress")]
        resp_items = [f"{en}: {'present' if clinical_data.get(cn, '否') == '是' else 'absent'}" for cn, en in resp_map]
        clinical_parts.append("Respiratory symptoms: " + "; ".join(resp_items) + ".")
        sys_map = [("消瘦", "emaciation"), ("发热", "fever"), ("声音嘶哑", "hoarseness"), ("其它疼痛", "other pain"), ("麻木", "numbness"), ("杵状指", "digital clubbing")]
        sys_items = [f"{en}: {'present' if clinical_data.get(cn, '否') == '是' else 'absent'}" for cn, en in sys_map]
        clinical_parts.append("Systemic symptoms: " + "; ".join(sys_items) + ".")
        parts.append("\n".join(clinical_parts))

        sensor_parts = ["[Sensor Response]"]
        for grp_name, grp_stats in grp.items():
            mean_g = f"{grp_stats['mean'][b].item():.3f}"
            std_g = f"{grp_stats['std'][b].item():.3f}"
            rng_g = f"{grp_stats['range'][b].item():.3f}"
            slope_val = grp_stats['slope'][b].item()
            trend_g = "rising" if slope_val > 0.001 else ("declining" if slope_val < -0.001 else "stable")
            desc = self.sensor_groups[grp_name]["description"]
            sensor_parts.append(f"  {grp_name} ({desc}): mean={mean_g}, std={std_g}, range={rng_g}, trend={trend_g}({slope_val:+.4f})")
        parts.append("\n".join(sensor_parts))

        parts.append("[Reasoning]\n  Now synthesize the evidence from all three dimensions:\n  - Risk factors: How do demographics and lifestyle history affect probability?\n  - Symptoms: Do the respiratory and systemic findings align with lung malignancy?\n  - Sensor patterns: Do the e-nose response signatures match cancer-associated profiles?\n  Weigh the combined evidence to reach a diagnostic conclusion.")
        parts.append("[Assessment]\n  Based on the integrated analysis of clinical profile and sensor response, the diagnosis is:")

        return "\n".join(parts)


class PromptEncoder(nn.Module):
    SUPPORTED_LLM_TYPES = {
        'gpt2': 'openai-community/gpt2',
        'gpt2-medium': 'openai-community/gpt2-medium',
        'gpt2-large': 'openai-community/gpt2-large',
        'gpt2-xl': 'openai-community/gpt2-xl',
    }

    def __init__(self, llm_type: str = 'gpt2', llm_path: str = None, freeze_llm: bool = True, max_prompt_length: int = 1024):
        super().__init__()
        self.llm_type = llm_type.lower()
        self.max_prompt_length = max_prompt_length

        if llm_path is None:
            llm_path = self.SUPPORTED_LLM_TYPES[self.llm_type]

        from transformers import AutoTokenizer, GPT2Model
        self.tokenizer = AutoTokenizer.from_pretrained(llm_path, padding_side='right')
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.llm = GPT2Model.from_pretrained(llm_path)
        self.llm_dim = self.llm.config.hidden_size

        if freeze_llm:
            for param in self.llm.parameters():
                param.requires_grad = False

        self.prompt_builder = StructuredPromptBuilder()

    def forward(self, clinical_data, sensor_stats, device: torch.device, batch_size: int = 1):
        if clinical_data is None:
            prompt_texts = ["Classify lung cancer risk based on electronic nose sensor data."] * batch_size
        elif isinstance(clinical_data, dict):
            prompt_texts = [self.prompt_builder.build(clinical_data, sensor_stats, sample_idx=0)] * batch_size
        else:
            prompt_texts = [self.prompt_builder.build(cd, sensor_stats, sample_idx=i) for i, cd in enumerate(clinical_data)]

        all_last_hidden = []
        for i in range(batch_size):
            encoded = self.tokenizer(prompt_texts[i], padding=False, truncation=True, max_length=self.max_prompt_length, return_tensors='pt')
            input_ids_i = encoded['input_ids'].to(device)
            attention_mask_i = encoded['attention_mask'].to(device)

            prompt_emb_i = self.llm.get_input_embeddings()(input_ids_i)

            with torch.no_grad():
                llm_out = self.llm(inputs_embeds=prompt_emb_i, attention_mask=attention_mask_i)

            last_token_hidden = llm_out.last_hidden_state[:, -1:, :].float().detach()
            last_token_hidden = last_token_hidden + prompt_emb_i[:, -1:, :] - prompt_emb_i[:, -1:, :].detach()
            all_last_hidden.append(last_token_hidden)

        prompt_embeddings = torch.cat(all_last_hidden, dim=0)
        return prompt_embeddings
