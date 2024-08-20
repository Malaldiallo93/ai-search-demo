import os
import sys
import json
import gradio as gr
import numpy as np
# Use a pipeline as a high-level helper
import pymupdf
import torch
import time
import cohere

# from getkey import getkey, keys
from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Tuple,
    Union
)
from pathlib import Path

from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import PromptTemplate
from langchain.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from langchain_core.runnables import chain
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from pprint import pp
from embedding_model import (
    DB_NAME,
    EMBEDDINGS
)

K = 50
N = 25
search_kwargs = {'k':K}
DB = FAISS.load_local(DB_NAME, EMBEDDINGS, allow_dangerous_deserialization=True).as_retriever(search_kwargs=search_kwargs)
COMPRESSOR_FLASH = FlashrankRerank(top_n=N)
COMPRESSION_RETRIEVER_FLASH = ContextualCompressionRetriever(
    base_compressor=COMPRESSOR_FLASH,
    base_retriever=DB
)

COMPRESSOR_COHERE = CohereRerank(top_n=N, model='rerank-english-v3.0')

COMPRESSION_RETRIEVER_COHERE = ContextualCompressionRetriever(
    base_compressor=COMPRESSOR_COHERE,
    base_retriever=DB
)


client_openai = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY")
)


# co = cohere.Client(api_key=os.environ('COHERE_API_KEY'))

def add_text(history, text: str):
    # if not text:
    #     raise gr.Error('enter text')
    history = history + [(text,'')]
    return history

def remove_duplicate_docs(docs, k=10):
    new_docs = []
    unique_ids = set()
    for doc in docs:
        if doc.metadata['file_id'] not in unique_ids:
            new_docs.append(doc)
            unique_ids.add(doc.metadata['file_id'])
            if len(unique_ids) >= k:
                break
    return new_docs

def rank_reordering(docs, k=10):
    rerank_ranking = {doc.metadata['file_id']: [] for doc in docs}
    n = len(docs)
    for i, doc in enumerate(docs):
        i +=1
        rerank_ranking[doc.metadata['file_id']] += [(n/i) * doc.metadata['relevance_score']]
        # print(f"{doc.metadata['file_id']} : {n/i} * {doc.metadata['relevance_score']} = {(n/i) * doc.metadata['relevance_score']}")
    # pp(rerank_ranking)
    rerank_keys = rerank_ranking.keys()
    avg_ranking = {key : np.sum(rerank_ranking[key]) for key in rerank_keys}
    avg_ranking = dict(sorted(avg_ranking.items(), key=lambda x : x[1], reverse=True))
    # pp(avg_ranking)
    new_docs = []
    already_in_keys = set()
    new_order_keys = list(avg_ranking.keys())
    cpt = 0
    while cpt < len(new_order_keys):
        for doc in docs:
            if doc.metadata['file_id'] == new_order_keys[cpt] and new_order_keys[cpt] not in already_in_keys:
                new_docs.append(doc)
                already_in_keys.add(new_order_keys[cpt])
                cpt +=1
                break
    return new_docs[:k]

def pad(s, length, c=' ', side='r'):
    while len(s) < length:
        if side=='r':
            s = s + c
        elif side=='l':
            s = c + s
    return s[:length]

def prompt_ranking(history, search_text, threshold):
    
    print(f'''Search text : {search_text}''')
    
    docs_cohere = COMPRESSION_RETRIEVER_COHERE.invoke(
        input=search_text
    )        
    response_content = ''
    padding = 50
    for i, doc_cohere in enumerate(docs_cohere):
        if doc_cohere.metadata['relevance_score'] <= threshold:
            continue
        doc_cohere_cat = doc_cohere.metadata['category']
        
        doc_cohere_score = doc_cohere.metadata['relevance_score']
        doc_cohere_id = '/'.join((doc_cohere_cat, doc_cohere.metadata["file_id"]))

        line = f'''<pre>{i+1:02}. {doc_cohere_id!s:<{padding}.{padding}} | Extract => {doc_cohere.page_content!s:<{padding}.{padding}} | Score : {doc_cohere_score:0.4f} |\n</pre>'''
        
        # print(line)
        response_content += line
    print(response_content)

    history = [[None, '']]
    for char in response_content:
        history[-1][-1] += char
        time.sleep(0.001)
        yield history


def render_offer(history, filepath):
    with open(filepath, 'r') as f:
        data = '\n'.join(f.readlines())
    return history, data


def clear_chatbot(history, text):
    return '',''

def clear_offer(file):
    return None, None

def empty_bar(value):
    value = ''
    return value

def active_button(input_box):
    if input_box == "":
        return gr.Button(interactive=False)
    else:
        return gr.Button(interactive=True)

# var = getkey()

with gr.Blocks(title="Search CV") as demo:
    with gr.Column():
        with gr.Row():
            search_bar = gr.Textbox(
                placeholder='Enter search here...',
                label='Search bar',
                container=False,
                scale=3
            )
            slider = gr.Slider(
                minimum=0.,
                maximum=1.,
                value=0.5,
                step=0.05,
                scale=1,
                interactive=True,
                label='Threshold',
                container=False
            )
            btn_send = gr.Button(
                value='Search',
                interactive=False,
                scale=1
            )
        chatbot = gr.Chatbot(
            elem_id='chatbot',
            height=500,
            bubble_full_width=False,
        )
        # output_result = gr.Chatbot(
        #     label='Output results',
        #     lines=25,
        #     max_lines=30,
        #     interactive=False,
        # )
        
    with gr.Row():            
        clear_btn = gr.ClearButton(value='🔄 Clear history')
        
    search_bar.input(
        fn=active_button,
        inputs=[search_bar],
        outputs=[btn_send]
    )
    btn_send.click(
        fn=prompt_ranking,
        inputs=[chatbot, search_bar, slider],
        outputs=[chatbot]
    )
    search_bar.submit(
        fn=prompt_ranking,
        inputs=[chatbot, search_bar, slider],
        outputs=[chatbot]
    )

    clear_btn.click(
        fn=clear_chatbot,
        inputs=[chatbot, search_bar],
        outputs=[chatbot, search_bar]
    )

demo.launch()



# if __name__ == "__main__":
#     main()