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
from langchain.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever
)
from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from langchain_core.runnables import chain
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from langchain_community.document_compressors.openvino_rerank import OpenVINOReranker
from langchain_community.retrievers import BM25Retriever
from pprint import pp
from sklearn.preprocessing import MinMaxScaler
from embedding_model import (
    DB_NAME,
    EMBEDDINGS,
)

# Configuration for the retrieval and compression system
N = 25  # Number of top reranked results
K = 50  # Number of top results to retrieve
ALPHA = 0.5

# Load the FAISS vector store for efficient document retrieval
DB = FAISS.load_local(DB_NAME, EMBEDDINGS, allow_dangerous_deserialization=True)
search_kwargs = {'k': K}  # Search parameters for retrieval

all_docs = DB.similarity_search('', k=DB.index.ntotal)
BM25_index = BM25Retriever.from_documents(all_docs)
BM25_index.k = K

RETRIEVER = EnsembleRetriever(
    retrievers=[
        DB.as_retriever(search_kwargs=search_kwargs),
        BM25_index
    ],
    weights=[ALPHA, 1-ALPHA]
)



COMPRESSOR_COHERE = CohereRerank(top_n=N, model='rerank-english-v3.0')
COMPRESSION_RETRIEVER = ContextualCompressionRetriever(
    base_compressor=COMPRESSOR_COHERE,
    base_retriever=RETRIEVER
)

def rank_reordering(docs: List[Document], k: int = 10) -> List[Document]:
    """
    Reorder documents based on a computed relevance score and return the top `k` documents.

    Args:
        docs (List[Document]): List of documents to be reordered.
        k (int): Number of top documents to return. Default is 10.

    Returns:
        List[Document]: List of top `k` reordered documents.
    """
    rerank_ranking = {doc.metadata['file_id']: [] for doc in docs}
    n = len(docs)
    for i, doc in enumerate(docs):
        i += 1
        rerank_ranking[doc.metadata['file_id']] += [(n / i) * doc.metadata['relevance_score']]
    
    rerank_keys = rerank_ranking.keys()
    avg_ranking = {key: np.sum(rerank_ranking[key]) for key in rerank_keys}
    avg_ranking = dict(sorted(avg_ranking.items(), key=lambda x: x[1], reverse=True))
    
    new_docs = []
    already_in_keys = set()
    new_order_keys = list(avg_ranking.keys())
    cpt = 0
    while cpt < len(new_order_keys):
        for doc in docs:
            if doc.metadata['file_id'] == new_order_keys[cpt] and new_order_keys[cpt] not in already_in_keys:
                new_docs.append(doc)
                already_in_keys.add(new_order_keys[cpt])
                cpt += 1
                break
    return new_docs[:k]

def flatten(list_of_lists: List[List[str]]) -> List[str]:
    """
    Flatten a list of lists into a single list.

    Args:
        list_of_lists (List[List[str]]): List of lists to flatten.

    Returns:
        List[str]: Flattened list.
    """
    return [doc for sublist in list_of_lists for doc in sublist]

def get_single_search(search_text: str) -> List[Document]:
    """
    Perform a single search and return a list of documents.

    Args:
        search_text (str): The search query.

    Returns:
        List[Document]: List of documents retrieved based on the search query.
    """
    print(f'Search text: {search_text}')
    docs = COMPRESSION_RETRIEVER.invoke(input=search_text)
    return docs

def sum_scores(docs: List[Document]) -> float:
    """
    Sum the relevance scores of a list of documents.

    Args:
        docs (List[Document]): List of documents.

    Returns:
        float: Total sum of relevance scores.
    """
    total_score = np.sum([doc.metadata['relevance_score'] for doc in docs])
    return total_score

def sort_and_scale(scores: List[Tuple[Document, float]], threshold: float) -> List[List[Union[Document, float]]]:
    """
    Sort and scale document scores, and filter based on a threshold.

    Args:
        scores (List[Tuple[Document, float]]): List of tuples containing documents and their scores.
        threshold (float): Scaling threshold.

    Returns:
        List[List[Union[Document, float]]]: List of documents and 
        their scaled scores after applying the threshold.
    """
    scores = list(sorted(scores, key=lambda x: x[1], reverse=True))
    docs, scores = zip(*scores)
    scores = np.array(scores)
    scaler = MinMaxScaler()
    tmp = scaler.fit_transform(scores.reshape(-1, 1))
    indices = np.where(tmp.squeeze() > threshold)[0]
    scores = tmp[indices]
    docs = docs[:indices[-1] + 1]
    return [[doc, score] for doc, score in zip(docs, scores)]

def aggregate_multiple_search(docs: List[List[Document]], threshold: float) -> List[List[Union[Document, float]]]:
    """
    Aggregate results from multiple searches, sum their scores, and apply a threshold.

    Args:
        docs (List[List[Document]]): List of document lists from multiple searches.
        threshold (float): Threshold for filtering.

    Returns:
        List[List[Union[Document, float]]]: Aggregated results with documents
        and their scores after applying the threshold.
    """
    initial_search_docs = docs[0]
    new_docs_search = []
    for initial in initial_search_docs:
        new_docs = []
        if initial.metadata['file_id'] not in [doc[0][0].metadata['file_id'] for doc in new_docs_search]:
            new_docs.append(initial)
            initial_id = '/'.join((initial.metadata['category'], initial.metadata['file_id']))
            for other_search in docs[1:]:
                for other in other_search:
                    other_id = '/'.join((other.metadata['category'], other.metadata['file_id']))
                    
                    other_copy = copy.deepcopy(other)
                    other_copy.metadata['content_id'] = '-' * len(str(other.metadata['content_id']))
                    other_copy.metadata['file_id'] = '-' * len(other.metadata['file_id'])
                    other_copy.metadata['category'] = '-' * len(other.metadata['category'])

                    if initial_id == other_id:
                        new_docs.append(other_copy)
        else:
            continue
        new_docs_search.append([new_docs, sum_scores(new_docs)])
    sorted_docs_search = sort_and_scale(new_docs_search, threshold=threshold)
    return sorted_docs_search

def set_line(doc: Document, cpt: int, score: str = '') -> str:
    """
    Create a formatted string representation of a document for display.

    Args:
        doc (Document): Document to format.
        cpt (int): Index of the document.
        score (str, optional): Scaled score to include in the output. Default is ''.

    Returns:
        str: Formatted string representing the document.
    """
    padding = 50
    doc_cat = doc.metadata['category']
    doc_id = '/'.join((doc_cat, doc.metadata["file_id"]))
    
    doc_score = doc.metadata['relevance_score']
    doc_idx = doc.metadata['content_id']
    if score == '':
        line = f'''<pre>{cpt:02}. ({doc_idx:02}) {doc_id!s:<{padding}.{padding}} | Extract => {doc.page_content!s:<{padding}.{padding}} | Score : {doc_score:0.4f} |</pre>\n'''
    else:
        line = f'''<pre>{cpt:02}. ({doc_idx:02}) {doc_id!s:<{padding}.{padding}} | Extract => {doc.page_content!s:<{padding}.{padding}} | Score : {doc_score:0.4f} | Scaled : {score:0.4f}</pre>\n'''
        line += '-' * len(line) + '\n'
    
    return line

def keep_first_occ(docs: List[Document]) -> List[Document]:
    """
    Remove duplicate documents, keeping only the first occurrence based on file ID.

    Args:
        docs (List[Document]): List of documents to filter.

    Returns:
        List[Document]: List with duplicate documents removed.
    """
    already_in = []
    no_dupplicates = []
    for doc in docs:
        if doc.metadata['file_id'] not in already_in:
            no_dupplicates.append(doc)
            already_in.append(doc.metadata['file_id'])
    return no_dupplicates

def print_results(search_text: str, threshold: float, is_multiple: bool) -> str:
    """
    Print formatted results based on search text and threshold.

    Args:
        search_text (str): Search query.
        threshold (float): Threshold for filtering results.
        is_multiple (bool): Whether to perform multiple searches.

    Returns:
        str: Formatted string of search results.
    """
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
            raise gr.Error(message='You need to separate search words with commas(\",\").', duration=3)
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
                if i == len(docs_user) - 1:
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
                response_content += line
        else:
            line = set_line(
                doc=doc,
                cpt=cpt,
            )
            response_content += line
        cpt += 1
    return response_content

def prompt_ranking(history: List[List[Any]], search_text: str, threshold: float, is_multiple: bool) -> Any:
    """
    Generate a ranking of search results and simulate typing animation for a chatbot.

    Args:
        history (List[List[Any]]): Chat history for the chatbot.
        search_text (str): Search query.
        threshold (float): Threshold for filtering results.
        is_multiple (bool): Whether to perform multiple searches.

    Yields:
        Any: Updated chat history with simulated typing effect.
    """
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

def render_offer(history: List[List[Any]], filepath: str) -> Tuple[List[List[Any]], str]:
    """
    Render an offer by reading the content from a file and returning it along with chat history.

    Args:
        history (List[List[Any]]): Chat history.
        filepath (str): Path to the file containing offer data.

    Returns:
        Tuple[List[List[Any]], str]: Updated chat history and file content.
    """
    with open(filepath, 'r') as f:
        data = '\n'.join(f.readlines())
    return history, data

def clear_chatbot(history: List[List[Any]], text: str) -> Tuple[str, str]:
    """
    Clear the chatbot history and reset input text.

    Args:
        history (List[List[Any]]): Current chat history.
        text (str): Input text to reset.

    Returns:
        Tuple[str, str]: Cleared chat history and reset input text.
    """
    return '', ''

def clear_offer(file: Optional[str]) -> Tuple[None, None]:
    """
    Clear the offer by resetting the file content.

    Args:
        file (Optional[str]): Path to the offer file.

    Returns:
        Tuple[None, None]: Cleared offer content and file path.
    """
    return None, None

def empty_bar(value: Any) -> str:
    """
    Provide an empty string for a progress bar or similar UI component.

    Args:
        value (Any): Input value.

    Returns:
        str: Empty string.
    """
    return ''

def active_button(input_box: str) -> gr.Button:
    """
    Enable or disable a button based on input box content.

    Args:
        input_box (str): Content of the input box.

    Returns:
        gr.Button: Enabled or disabled button.
    """
    if input_box == "":
        return gr.Button(interactive=False)
    else:
        return gr.Button(interactive=True)

def active_multi_search(input_box: str) -> gr.Checkbox:
    """
    Enable or disable the multiple search checkbox based on input box content.

    Args:
        input_box (str): Content of the input box.

    Returns:
        gr.Checkbox: Enabled or disabled checkbox.
    """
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

# UI definition using Gradio
with gr.Blocks(title="Search CV") as demo:
    with gr.Column():
        with gr.Row():
            search_bar = gr.Textbox(
                placeholder='Enter search here...',
                label='Search bar',
                scale=3
            )
            slider = gr.Slider(
                minimum=0.,
                maximum=1.,
                value=0.5,
                step=0.05,
                interactive=True,
                show_label=True,
                label='Threshold'
            )
            multiple_search = gr.Checkbox(
                value=False,
                show_label=True,
                label='Multiple search ?',
                scale=1
            )
            btn_send = gr.Button(
                value='Search',
                interactive=False,
                scale=1
            )
        chatbot = gr.Chatbot(
            elem_id='chatbot',
            height=500,
            bubble_full_width=False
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
