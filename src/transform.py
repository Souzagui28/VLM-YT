# aqui seria a parte Transform do ETL, teria o código relacionado ao tratamento dos dados recebidos da API do Youtube

import pandas as pd
import concurrent.futures
import requests
import os

def try_download_thumbnail(url, video_id, event_images_path):
    response = requests.get(url)

    file_path = os.path.join(event_images_path,f"{video_id}.jpg")
    if response.status_code == 200:
        with open(file_path, "wb") as file:
            file.write(response.content)
    
    return [video_id, response.status_code]


def download_thumbnails(search_df, event_images_path):
    # checa as thumbnails e faz o download das imagens para a pasta
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=50)
    url_videoId_list = search_df[["thumbnail", "video_id"]].to_numpy().tolist()
    threads = [executor.submit(try_download_thumbnail, url, video_id, event_images_path) for url, video_id in url_videoId_list]
    thumbnails_status_code = [thread.result() for thread in threads ]

    # grava o caminho local das imagens no dataframe
    search_df['thumbnail_path'] = [os.path.join(event_images_path, f"{video_id}.jpg") for video_id in search_df["video_id"] ]

    # retorna uma lista de thumbnails que não deu pra baixar por erro e o dataframe atualizado com os caminhos
    return thumbnails_status_code, search_df

def clean_repeated_video_ids(raw_search_df):
    search_df_without_duplicates = raw_search_df.drop_duplicates()

    total_video_ids = len(raw_search_df) 
    print(f"Total de vídeos {total_video_ids}")

    unique_video_ids = raw_search_df['video_id'].unique()
    print(f"Total de vídeos únicos {len(unique_video_ids)}")

    total_repeated_videos = total_video_ids - len(unique_video_ids)
    print(f"Total de vídeos repetidos excluídos {total_repeated_videos}")

    return search_df_without_duplicates

def clean_not_downloable_thumbnails(search_df_with_thumbnails, thumbnails_status_code):
    # adiciona à lista de exclusão os vídeo_ids das thumbnails que deram erro para baixar
    video_ids_for_not_downloable_thumbnails = []
    for video_id, status_code in thumbnails_status_code:
        if status_code != 200:
            video_ids_for_not_downloable_thumbnails.append(video_id)
    
    # quantidade de thumbnails que deram erro
    total_urls = len(video_ids_for_not_downloable_thumbnails)
    if total_urls > 0:
        print(f"Não foi possível baixar um total de {total_urls} imagens")

    # exclui as thumbnails que deram erro
    clean_df = search_df_with_thumbnails[~search_df_with_thumbnails['video_id'].isin(video_ids_for_not_downloable_thumbnails)]
    return clean_df

def prepare_dataset(raw_search_csv_path, event_images_path):
    """
    A ideia é limpar o dataset com os links de imagens que não funcionarem e baixar as imagens para uma pasta
    
    :param csv_path: Description
    """
    # leitura do dataframe bruto inicial
    raw_search_df = pd.read_csv(raw_search_csv_path, index_col=False)

    # remoção de cópias metadados repetidos
    search_df_without_duplicates = clean_repeated_video_ids(raw_search_df)
    
    # baixa as imagens e atualiza o dataframe com os paths delas
    thumbnails_status_code, search_df_with_thumbnails = download_thumbnails(search_df_without_duplicates, event_images_path)
    
    # remove metadados de vídeos em que a thumbnail deu erro
    clean_search_df = clean_not_downloable_thumbnails(search_df_with_thumbnails, thumbnails_status_code)

    # salva o dataframe final no caminho do evento
    clean_search_csv_path = raw_search_csv_path.split('_raw.csv')[0]+'.csv' 
    clean_search_df.to_csv(clean_search_csv_path, index=False)

def clean_not_available_videos(search_csv_path, annotated_csv_path):
    annotated_df = pd.read_csv(annotated_csv_path, index_col=False)
    inference_df    = pd.read_csv(search_csv_path, index_col=False)

    video_ids_to_keep = annotated_df[annotated_df['ground_truth']!= "Pular"]['video_id']
    clean_annotated_df = annotated_df[annotated_df['video_id'].isin(video_ids_to_keep)]
    clean_inference_df = inference_df[inference_df['video_id'].isin(video_ids_to_keep)]    

    clean_annotated_csv_path = annotated_csv_path.split('.csv')[0] + '_clean.csv'
    clean_inference_csv_path = search_csv_path.split('.csv')[0] + '_clean.csv'
    
    clean_annotated_df.to_csv(clean_annotated_csv_path, index=False)
    clean_inference_df.to_csv(clean_inference_csv_path, index=False)