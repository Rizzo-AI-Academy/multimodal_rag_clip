import numpy as np
import torch
from PIL import Image
import open_clip
import os
from qdrantquery import insert_vector, query
from tqdm import tqdm
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
tokenizer = open_clip.get_tokenizer('ViT-B-32')

img_path = "dataset/000000.png"

# Ottieni l'embedding di un'immagine dal suo img_path
def get_image_embedding(img_path):
  image = preprocess(Image.open(img_path)).unsqueeze(0)
  with torch.no_grad(), torch.cuda.amp.autocast():
    image_features = model.encode_image(image)
    image_features /= image_features.norm(dim=-1, keepdim=True)
    return image_features[0]

# Ottenere Embedding dalla query_text
def get_query_embedding(text):
  text = tokenizer([text])
  with torch.no_grad(), torch.cuda.amp.autocast():
    text_features = model.encode_text(text)
    text_features /= text_features.norm(dim=-1, keepdim=True)
  return text_features[0]

def query_text(text):
  query_embedd = get_query_embedding(text)
  hits = query(query_embedd, 100)
  imgs_uri = list(map(lambda x: x.payload['img_path'], hits))
  return imgs_uri

# Ciclo for per indicizzare le immagini su Qdrant
def indicizza_imgs():
  for idx, filepath in tqdm(enumerate(os.listdir("dataset"))):
    if not filepath.endswith(".png"):
      continue
    img_path = os.path.join("dataset", filepath)
    img_embedding = get_image_embedding(img_path)
    insert_vector(img_embedding, img_path, idx)