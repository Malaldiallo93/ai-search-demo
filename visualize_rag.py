import os 
import sys
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt

from tqdm import tqdm
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from umap.umap_ import UMAP
from embedding_model import (
    DB_NAME,
    EMBEDDINGS,
    EMBDDEDING_MODEL
)
MODEL = SentenceTransformer(
    model_name_or_path=EMBDDEDING_MODEL,
    trust_remote_code=True
)
DB = FAISS.load_local(DB_NAME, EMBEDDINGS, allow_dangerous_deserialization=True)



def save_vectorstore_to_csv(csv_dest:str='react_embeddings.csv'):
    data = []
    for key in DB.docstore.__dict__.keys():
        for _, v in tqdm(DB.docstore.__dict__[key].items()):
            emb = str(MODEL.encode(v.page_content).tolist()).replace(' ', '').replace('[', '').replace(']', '')
            dict_line = {
                'embeddings': emb,
                'page_content': v.page_content,
                'metadata': v.metadata
            }
            data.append(dict_line)
    df = pd.DataFrame(
        data=data
    )
    df.to_csv(csv_dest, index=False)

def load_csv_embeddings(csv_file):
    df = pd.read_csv(csv_file)
    embeddings = df['embeddings']
    df['np_embeddings'] = embeddings.apply(lambda x: np.fromstring(x, sep=','))
    df['metadata'] = df['metadata'].apply(eval)
    file_ids = [d['file_id'] for d in df['metadata']]
    df['file_ids'] = file_ids
    return df

def get_cmap(n, name='hsv'):
    '''Returns a function that maps each index in 0, 1, ..., n-1 to a distinct 
    RGB color; the keyword argument name must be a standard mpl colormap name.'''
    return plt.get_cmap(name, n)

def plt_query(reducer, query, color:str='black'):
    q_embed = MODEL.encode([query])
    reduced_query = reducer.transform(q_embed)
    plt.scatter(reduced_query[:, 0], reduced_query[:, 1], c=color, marker='x')

def reduce_dim(df):
    reducer = UMAP()
    embeddings = np.array([np.array(x) for x in df['np_embeddings'].values])
    reduced_embeddings = reducer.fit_transform(embeddings)
    df['reduced_embeddings_x'] = reduced_embeddings[:, 0]
    df['reduced_embeddings_y'] = reduced_embeddings[:, 1]
    file_ids = np.unique(df['file_ids'])
    cmap = get_cmap(len(file_ids))    
    for i, file_id in tqdm(enumerate(file_ids)):
        x = df[df['file_ids'] == file_id]['reduced_embeddings_x']
        y = df[df['file_ids'] == file_id]['reduced_embeddings_y']
        # print(file_embs)
        plt.scatter(x, y, c=cmap(i), alpha=0.2)
    
    query = 'react'
    plt_query(
        reducer=reducer,
        query=query,
    )
    query = 'JSX'
    plt_query(
        reducer=reducer,
        query=query,
        color='red'
    )
    
    plt.show()
    
if __name__ == '__main__':
    
    csv_file = 'react_embeddings.csv'
    # Uncomment to save vectorstore the first time.
    # save_vectorstore_to_csv(csv_dest=csv_file)
    
    df = load_csv_embeddings(csv_file)
    print('Loaded csv file...')
    reduce_dim(df=df)