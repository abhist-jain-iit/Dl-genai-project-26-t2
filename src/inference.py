import argparse
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

from utils import build_text, probs_to_top3


def main(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    base_model = AutoModelForSequenceClassification.from_pretrained(args.base_model_name, num_labels=5)
    model = PeftModel.from_pretrained(base_model, args.model_dir)
    model.eval()

    test_df = pd.read_csv(args.test_csv)
    test_df["text"] = test_df.apply(build_text, axis=1)

    all_probs = []
    with torch.no_grad():
        for text in test_df["text"]:
            inputs = tokenizer(text, truncation=True, max_length=args.max_length, padding="max_length", return_tensors="pt")
            probs = torch.softmax(model(**inputs).logits, dim=1).numpy()[0]
            all_probs.append(probs)

    predictions = probs_to_top3(pd.DataFrame(all_probs).values)

    submission = pd.DataFrame({"id": test_df["id"], "Prediction": predictions})
    submission.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(submission)} predictions to {args.output_csv}")
    print(submission.head())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_csv", default="data/test.csv")
    parser.add_argument("--model_dir", default="models/model2-roberta-lora")
    parser.add_argument("--base_model_name", default="roberta-base")
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--output_csv", default="submission/submission.csv")
    main(parser.parse_args())
