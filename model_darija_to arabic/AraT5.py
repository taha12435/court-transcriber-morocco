from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

def main():
    model_name = "Saidtaoussi/AraT5_Darija_to_MSA"
    
    print("Chargement du tokenizer et du modèle...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, use_auth_token=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du device : {device}")
    model.to(device)

    # Exemple de texte en Darija à traduire
    input_text = "آه، يالاه رجعت من شهر العسل ديالي في شفشاون"
    print(f"Texte d'entrée : {input_text}")

    # Tokenize et place les tenseurs sur le device (CPU ou GPU)
    inputs = tokenizer(input_text, return_tensors="pt", padding=True).to(device)

    # Génère la traduction
    outputs = model.generate(**inputs)

    # Décodage du résultat en texte
    translated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(f"Texte traduit : {translated_text}")

if __name__ == "__main__":
    main()
