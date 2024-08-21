import os
import sys
import json
import gradio as gr
import numpy as np
import copy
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
from langchain_community.document_compressors.openvino_rerank import OpenVINOReranker

from pprint import pp
from sklearn.preprocessing import MinMaxScaler
from embedding_model import (
    DB_NAME,
    EMBEDDINGS
)

K = 50
N = 25
search_kwargs = {'k':K}
DB = FAISS.load_local(DB_NAME, EMBEDDINGS, allow_dangerous_deserialization=True).as_retriever(search_kwargs=search_kwargs)
# COMPRESSOR_FLASH = FlashrankRerank(top_n=N)
# COMPRESSION_RETRIEVER = ContextualCompressionRetriever(
#     base_compressor=COMPRESSOR_FLASH,
#     base_retriever=DB
# )

COMPRESSOR_COHERE = CohereRerank(top_n=N, model='rerank-english-v3.0')

COMPRESSION_RETRIEVER = ContextualCompressionRetriever(
    base_compressor=COMPRESSOR_COHERE,
    base_retriever=DB
)

# ov_kwargs = {'use_cache':True, 'device':'mps','framework':'pt'}
# OV_MODEL_NAME = 'BAAI/bge-reranker-large'
# OV_COMPRESSOR = OpenVINOReranker(
#     model_name_or_path=OV_MODEL_NAME,
#     top_n=N,
#     model_kwargs=ov_kwargs
# )
# COMPRESSION_RETRIEVER = ContextualCompressionRetriever(
#     base_compressor=OV_COMPRESSOR, base_retriever=DB
# )


# client_openai = OpenAI(
#     api_key=os.environ.get("OPENAI_API_KEY")
# )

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

def flatten(list_of_lists:List[List[str]]) -> List[str]:
    """Flatten a list of list.
    Args:
        list_of_lists (List[List[str]]): List of lists to flatten.
    Returns:
        List[str]: Flattened list.
    """
    # print(list_of_lists)

    return [doc for list in list_of_lists for doc in list]

def get_single_search(search_text):
    print(f'''Search text : {search_text}''')
    # docs_cohere = COMPRESSION_RETRIEVER_COHERE.invoke(
    #     input=search_text
    # )
    docs = COMPRESSION_RETRIEVER.invoke(
        input=search_text
    )
    return docs

def sum_scores(docs):
    total_score = np.sum([doc.metadata['relevance_score'] for doc in docs])
    return total_score

def sort_and_scale(scores, threshold):
    scores = list(sorted(scores, key=lambda x : x[1], reverse=True))
    docs, scores = zip(*scores)
    scores = np.array(scores)
    scaler = MinMaxScaler()
    tmp = scaler.fit_transform(scores.reshape(-1, 1))
    indices = np.where(tmp.squeeze() > threshold)[0]
    scores = tmp[indices]
    docs = docs[:indices[-1]+1]
    return [[doc, score] for doc, score in zip(docs, scores)]


def aggregate_multiple_search(docs:List[List[Document]], threshold:float):
    initial_search_docs = docs[0]
    new_docs_search = []
    for initial in initial_search_docs:
        new_docs = []
        # print(initial.metadata['file_id'] not in [doc[0][0].metadata['file_id'] for doc in new_docs_search])
        if initial.metadata['file_id'] not in [doc[0][0].metadata['file_id'] for doc in new_docs_search]:
            # pp([doc[0][0].metadata['file_id'] for doc in new_docs_search])
            # print(initial.metadata['file_id'])
            new_docs.append(initial)
            initial_id = '/'.join((initial.metadata['category'], initial.metadata['file_id']))
            for other_search in docs[1:]:
                for other in other_search:
                    other_id = '/'.join((other.metadata['category'], other.metadata['file_id']))
                    
                    other_copy = copy.deepcopy(other)
                    other_copy.metadata['content_id'] = '-'*len(str(other.metadata['content_id']))
                    other_copy.metadata['file_id'] = '-'*len(other.metadata['file_id'])
                    other_copy.metadata['category'] = '-'*len(other.metadata['category'])

                    if initial_id==other_id:
                        new_docs.append(other_copy)
        else:
            continue
        new_docs_search.append([new_docs, sum_scores(new_docs)])
        # print(new_docs_search[-1])
    sorted_docs_search = sort_and_scale(new_docs_search, threshold=threshold)
    return sorted_docs_search

def set_line(doc, cpt, score=''):
    padding = 50
    # if doc.metadata['relevance_score'] <= threshold:
    doc_cat = doc.metadata['category']
    doc_id = '/'.join((doc_cat, doc.metadata["file_id"]))
    
    doc_score = doc.metadata['relevance_score']
    doc_idx = doc.metadata['content_id']
    if score=='':
        line = f'''<pre>{cpt:02}. ({doc_idx:02}) {doc_id!s:<{padding}.{padding}} | Extract => {doc.page_content!s:<{padding}.{padding}} | Score : {doc_score:0.4f} |</pre>\n'''
    else:
        line = f'''<pre>{cpt:02}. ({doc_idx:02}) {doc_id!s:<{padding}.{padding}} | Extract => {doc.page_content!s:<{padding}.{padding}} | Score : {doc_score:0.4f} | Scaled : {score:0.4f}</pre>\n'''
        line += '-'*len(line)+'\n'
    
    return line
    # else:
    #     return ''

def keep_first_occ(docs):
    already_in = []
    no_dupplicates = []
    for doc in docs:
        if doc.metadata['file_id'] not in already_in:
            no_dupplicates.append(doc)
            already_in.append(doc.metadata['file_id'])
    return no_dupplicates

def print_results(search_text, threshold, is_multiple):
    if not is_multiple:
        docs = get_single_search(search_text=search_text)
        docs = [doc for doc in docs if doc.metadata['relevance_score'] > threshold]
        docs_file_id = [doc.metadata['file_id'] for doc in docs]
        docs_file_id = list(set(docs_file_id))
        docs = keep_first_occ(docs=docs)
    else:
        if ',' in search_text:
            searches = [elt for elt in search_text.split(',')]
        else:
            print('error')
            raise gr.Error(message='You need to separate search words with commas(\",\").',duration=3) 
        docs = []
        for search in searches:
            docs.append(get_single_search(search_text=search))
        docs = aggregate_multiple_search(
            docs=docs,
            threshold=threshold
        )
    response_content = ''
    cpt = 1
    for doc in docs:
        if isinstance(doc, List):
            docs_user, total_score = doc
            for i, doc in enumerate(docs_user):
                if i == len(docs_user)-1:
                    line = set_line(
                        doc=doc,
                        cpt=cpt,
                        score=float(total_score)
                    )
                else:
                    line = set_line(
                        doc=doc,
                        cpt=cpt,
                    )
                response_content +=line
        else:
            line = set_line(
                doc=doc,
                cpt=cpt,
            )
            response_content += line
        cpt+=1
    return response_content


def prompt_ranking(history, search_text, threshold, is_multiple):
    response_content = print_results(
        search_text=search_text,
        threshold=threshold,
        is_multiple=is_multiple
    )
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

def active_multi_search(input_box):
    if ',' in input_box:
        return gr.Checkbox(
                value=True,
                show_label=True,
                label='Multiple search ?',
                scale=1,
                interactive=True
            )
    else:
        return gr.Checkbox(
                value=False,
                show_label=True,
                label='Multiple search ?',
                scale=1,
                interactive=True
            )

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
                show_label=True,
                label='Threshold',
                container=False
            )
            multiple_search = gr.Checkbox(
                value=False,
                show_label=True,
                label='Multiple search ?',
                scale=1,
                interactive=True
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
        
    with gr.Row():            
        clear_btn = gr.ClearButton(value='🔄 Clear history')
        
    search_bar.input(
        fn=active_button,
        inputs=[search_bar],
        outputs=[btn_send]
    )
    search_bar.input(
        fn=active_multi_search,
        inputs=[search_bar],
        outputs=[multiple_search]
    )
    btn_send.click(
        fn=prompt_ranking,
        inputs=[chatbot, search_bar, slider, multiple_search],
        outputs=[chatbot]
    )
    search_bar.submit(
        fn=prompt_ranking,
        inputs=[chatbot, search_bar, slider, multiple_search],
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