import json
import random
from pathlib import Path
from typing import Dict, List, Any, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)

NOISE_PATTERNS_FILE = Path(__file__).parent / "noise_patterns.json"


def load_noise_patterns() -> Dict[str, Any]:
    if NOISE_PATTERNS_FILE.exists():
        with open(NOISE_PATTERNS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        logger.warning(f"噪声模式文件不存在: {NOISE_PATTERNS_FILE}")
        return _get_default_patterns()


class CodeNoiseInjector:
    
    def __init__(self, seed: Optional[int] = None, patterns: Dict[str, Any] = None):
        if seed is not None:
            random.seed(seed)
        
        if patterns is None:
            patterns = load_noise_patterns()
        
        self.language_keywords = patterns.get("language_keywords", {})
        self.synonyms = patterns.get("synonyms", {})
        self.insertion_templates = patterns.get("insertion_templates", {})
        self.deletion_candidates = patterns.get("deletion_candidates", {})
    
    def detect_language(self, code: str) -> str:
        code_lower = code.lower()
        scores = {}
        
        for lang, keywords in self.language_keywords.items():
            score = sum(1 for keyword in keywords if keyword in code_lower)
            scores[lang] = score
        
        return max(scores, key=scores.get) if scores else "python"
    
    def synonym_replacement(self, code: str, ratio: float = 0.1) -> str:
        language = self.detect_language(code)
        synonyms = self.synonyms.get(language, {})
        
        if not synonyms:
            return code
        
        words = code.split()
        if not words:
            return code
        
        num_replacements = max(1, int(len(words) * ratio))
        replacement_indices = random.sample(
            range(len(words)),
            min(num_replacements, len(words))
        )
        
        for idx in replacement_indices:
            word = words[idx]
            if word in synonyms:
                words[idx] = synonyms[word]
            else:
                stripped_word = word.strip("()[]{},.;:")
                if stripped_word in synonyms:
                    words[idx] = word.replace(stripped_word, synonyms[stripped_word])
        
        return " ".join(words)
    
    def random_insertion(self, code: str, ratio: float = 0.1) -> str:
        language = self.detect_language(code)
        
        templates = self.insertion_templates.get(language, [])
        if not templates:
            templates = self.language_keywords.get(language, [])
        
        if not templates:
            return code
        
        words = code.split()
        if not words:
            return code
        
        num_insertions = max(1, int(len(words) * ratio))
        
        for _ in range(num_insertions):
            insert_pos = random.randint(0, len(words))
            item_to_insert = random.choice(templates)
            words.insert(insert_pos, item_to_insert)
        
        return " ".join(words)
    
    def random_swap(self, code: str, ratio: float = 0.1) -> str:
        words = code.split()
        if len(words) < 2:
            return code
        
        num_swaps = max(1, int(len(words) * ratio))
        
        for _ in range(num_swaps):
            idx1, idx2 = random.sample(range(len(words)), 2)
            words[idx1], words[idx2] = words[idx2], words[idx1]
        
        return " ".join(words)
    
    def random_deletion(self, code: str, ratio: float = 0.1) -> str:
        words = code.split()
        if len(words) <= 1:
            return code
        
        num_deletions = max(1, int(len(words) * ratio))
        num_deletions = min(num_deletions, len(words) - 1)
        
        deletion_indices = random.sample(range(len(words)), num_deletions)
        deletion_indices.sort(reverse=True)
        
        for idx in deletion_indices:
            del words[idx]
        
        return " ".join(words)
    
    def inject_noise(
        self, 
        code: str, 
        noise_type: str, 
        noise_ratio: float = 0.1
    ) -> str:
        noise_functions = {
            "synonym": self.synonym_replacement,
            "insertion": self.random_insertion,
            "swap": self.random_swap,
            "deletion": self.random_deletion
        }
        
        if noise_type not in noise_functions:
            raise ValueError(f"Unknown noise type: {noise_type}")
        
        return noise_functions[noise_type](code, noise_ratio)


def create_noisy_dataset(
    samples: List[Dict[str, Any]],
    noise_injector: CodeNoiseInjector,
    noise_type: str,
    noise_ratio: float = 0.1
) -> List[Dict[str, Any]]:
    noisy_samples = []
    
    for sample in samples:
        noisy_code = noise_injector.inject_noise(
            sample["code"], noise_type, noise_ratio
        )
        
        noisy_positives = []
        for pos_sample in sample["positive"]["code_positive"]:
            noisy_pos_code = noise_injector.inject_noise(
                pos_sample["code"], noise_type, noise_ratio
            )
            noisy_positives.append({"code": noisy_pos_code})
        
        noisy_negatives = []
        for neg_sample in sample["negative"]["code_negative"]:
            noisy_neg_code = noise_injector.inject_noise(
                neg_sample["code"], noise_type, noise_ratio
            )
            noisy_negatives.append({"code": noisy_neg_code})
        
        noisy_sample = {
            "code": noisy_code,
            "positive": {"code_positive": noisy_positives},
            "negative": {"code_negative": noisy_negatives}
        }
        noisy_samples.append(noisy_sample)
    
    logger.info(
        f"已创建噪声数据集: 类型={noise_type}, "
        f"强度={noise_ratio}, 样本数={len(noisy_samples)}"
    )
    
    return noisy_samples


NOISE_TYPES = ["synonym", "insertion", "swap", "deletion"]
DEFAULT_NOISE_RATIOS = [0.05, 0.10, 0.15, 0.20]
