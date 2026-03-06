import pandas as pd
from pathlib import Path
from collections import defaultdict
import nltk

nltk.download("punkt")
nltk.download("punkt_tab")


class PropagandaDataLoader:
    def __init__(self, data_dir):
        """
        data_dir should point to:
        data/raw/semeval_propaganda
        """
        self.data_dir = Path(data_dir)

        self.articles_dir   = self.data_dir / "train-articles"
        self.tc_labels_file = self.data_dir / "train-task2-TC.labels"

        if not self.articles_dir.exists():
            raise FileNotFoundError(f"Articles directory not found: {self.articles_dir}")
        if not self.tc_labels_file.exists():
            raise FileNotFoundError(f"TC labels file not found: {self.tc_labels_file}")

        self.tc_labels = self._load_tc_labels()

        self.techniques = [
            "Loaded_Language",
            "Name_Calling,Labeling",
            "Repetition",
            "Exaggeration,Minimisation",
            "Doubt",
            "Appeal_to_fear-prejudice",
            "Flag-Waving",
            "Causal_Oversimplification",
            "Slogans",
            "Appeal_to_Authority",
            "Black-and-White_Fallacy",
            "Thought-terminating_Cliches",
            "Whataboutism,Straw_Men,Red_Herring",
            "Reductio_ad_hitlerum",
            "Bandwagon,Reductio_ad_hitlerum",
            "Obfuscation,Intentional_Vagueness,Confusion",
            "Presenting_Irrelevant_Data",
            "Misrepresentation_of_Someone's_Position",
        ]

    def _load_tc_labels(self):
        labels = defaultdict(list)
        with open(self.tc_labels_file, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 4:
                    article_id, technique, start, end = parts
                    labels[article_id].append({
                        "technique": technique,
                        "start": int(start),
                        "end":   int(end),
                    })
        return labels

    def load_article(self, article_id):
        article_path = self.articles_dir / f"article{article_id}.txt"
        if article_path.exists():
            with open(article_path, encoding="utf-8") as f:
                return f.read()
        return None

    def create_dataset(self, article_ids):
        dataset = []
        for article_id in article_ids:
            text   = self.load_article(article_id)
            if text is None:
                continue
            labels = self.tc_labels.get(article_id, [])
            dataset.append({
                "article_id":    article_id,
                "text":          text,
                "labels":        labels,
                "num_techniques": len(labels),
            })
        return dataset

    def create_sentence_level_dataset(self, article_ids):
        from nltk.tokenize import sent_tokenize
        rows = []
        for article_id in article_ids:
            text = self.load_article(article_id)
            if text is None:
                continue
            labels    = self.tc_labels.get(article_id, [])
            sentences = sent_tokenize(text)

            current_pos = 0
            for sent in sentences:
                start = text.find(sent, current_pos)
                if start == -1:
                    continue
                end = start + len(sent)

                sent_techniques = {
                    lbl["technique"]
                    for lbl in labels
                    if not (lbl["end"] < start or lbl["start"] > end)
                }

                rows.append({
                    "article_id":    article_id,
                    "sentence":      sent,
                    "techniques":    list(sent_techniques),
                    "has_propaganda": len(sent_techniques) > 0,
                    "num_techniques": len(sent_techniques),
                })
                current_pos = end

        return pd.DataFrame(rows)

    def get_statistics(self, dataset):
        total_articles   = len(dataset)
        total_instances  = sum(item["num_techniques"] for item in dataset)
        technique_counts = {tech: 0 for tech in self.techniques}
        for item in dataset:
            for lbl in item["labels"]:
                if lbl["technique"] in technique_counts:
                    technique_counts[lbl["technique"]] += 1
        return {
            "total_articles":               total_articles,
            "total_propaganda_instances":   total_instances,
            "avg_techniques_per_article":   total_instances / total_articles if total_articles else 0,
            "technique_distribution":       technique_counts,
        }