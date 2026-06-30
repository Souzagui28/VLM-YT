# recebe um yaml e faz uma busca
import yaml
from utils.data_classes import SearchArgs, SearchConfig
import os 

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def parse_config(path:str) -> SearchConfig:
    raw = load_config(path)
    return SearchConfig(
        folder_name = raw["folder_name"],
        search_args = SearchArgs(**raw["SEARCH_ARGS"])
    )

def run_search(config_path: str):
    cfg = parse_config(config_path)

    # Criação dos caminhos e pastas
    event_path = os.path.join("data", cfg.folder_name)
    event_images_path = os.path.join(event_path, "images")
    os.makedirs(event_path, exist_ok=True)
    os.makedirs(event_images_path, exist_ok=True)
    
    # Busca no youtube 
    from src.extract import youtube_search
    raw_search_csv_path = os.path.join(event_path, f"{cfg.folder_name}_raw.csv")

    search_args = {
        'query':           cfg.search_args.query,
        'max_results':     cfg.search_args.max_results,
        'publishedBefore': cfg.search_args.publishedBefore,
        'publishedAfter':  cfg.search_args.publishedAfter
    }
    raw_search_df = youtube_search(**search_args)
    raw_search_df.to_csv(raw_search_csv_path, index=False)

    # # Tratamento dos dados do Youtube
    # from src.transform import prepare_dataset
    # prepare_dataset(raw_search_csv_path, event_images_path)


import argparse
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    # cfg = parse_config(args.config)
    #raw = load_config(args.config)
    #print(raw["PROMPT_ARGS"]["TEMPLATE_PROMPT"].format(title="oi", video_description="olá"))
    
    run_search(args.config)