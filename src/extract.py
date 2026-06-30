from googleapiclient.discovery import build
from dotenv import load_dotenv
import os
import re
import pandas as pd

load_dotenv()
DEVELOPER_KEY = os.getenv('DEVELOPER_KEY')
YOUTUBE_API_SERVICE_NAME = 'youtube'
YOUTUBE_API_VERSION = 'v3'

YOUTUBE_CATEGORY_MAP = {
    '1':  'Film & Animation',
    '2':  'Autos & Vehicles',
    '10': 'Music',
    '15': 'Pets & Animals',
    '17': 'Sports',
    '18': 'Short Movies',
    '19': 'Travel & Events',
    '20': 'Gaming',
    '21': 'Videoblogging',
    '22': 'People & Blogs',
    '23': 'Comedy',
    '24': 'Entertainment',
    '25': 'News & Politics',
    '26': 'Howto & Style',
    '27': 'Education',
    '28': 'Science & Technology',
    '29': 'Nonprofits & Activism',
    '30': 'Movies',
    '31': 'Anime/Animation',
    '32': 'Action/Adventure',
    '33': 'Classics',
    '34': 'Comedy',
    '35': 'Documentary',
    '36': 'Drama',
    '37': 'Family',
    '38': 'Foreign',
    '39': 'Horror',
    '40': 'Sci-Fi/Fantasy',
    '41': 'Thriller',
    '42': 'Shorts',
    '43': 'Shows',
    '44': 'Trailers',
}


def parse_duration(iso_duration: str) -> str:
    """Convert ISO 8601 duration (PT1H30M5S) to human-readable string."""
    match = re.match(r'PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?', iso_duration or '')
    if not match:
        return ''
    hours, minutes, seconds = (int(x) if x else 0 for x in match.groups())
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours > 1 else ''}")
    if minutes:
        parts.append(f"{minutes} minute{'s' if minutes > 1 else ''}")
    if seconds:
        parts.append(f"{seconds} second{'s' if seconds > 1 else ''}")
    return ' and '.join(parts) if parts else '0 seconds'


def get_video_ids(all_items_from_search_responses):
    return [item['id']['videoId'] for item in all_items_from_search_responses]


def get_video_details(youtube, video_ids):
    """Fetch video details in batches of 50 (API max). Returns {video_id: item}."""
    details = {}
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i:i + 50]
        response = youtube.videos().list(
            part='snippet,statistics,topicDetails,contentDetails',
            id=','.join(batch)
        ).execute()
        for item in response.get('items', []):
            details[item['id']] = item
    return details


def create_df(search_items, video_details):
    """Build DataFrame matching search results to video details by ID."""
    rows = []
    for item in search_items:
        video_id = item['id']['videoId']
        detail = video_details.get(video_id)
        if detail is None:
            continue  # vídeo deletado ou privado entre a busca e o fetch

        snippet = detail['snippet']

        category_id = snippet.get('categoryId', '')
        category = YOUTUBE_CATEGORY_MAP.get(category_id, category_id)

        tags = '|'.join(snippet.get('tags') or [])

        topic_urls = detail.get('topicDetails', {}).get('topicCategories') or []
        topic_categories = '|'.join(url.split('/')[-1].replace('_', ' ') for url in topic_urls)

        raw_duration = detail.get('contentDetails', {}).get('duration', '')
        duration = parse_duration(raw_duration)

        rows.append({
            'video_id':        video_id,
            'channel':         item['snippet']['channelTitle'],
            'title':           snippet['title'],
            'video_description': snippet['description'],
            'published_date':  item['snippet']['publishedAt'].split('T')[0],
            'thumbnail':       item['snippet']['thumbnails']['high']['url'],
            'category':        category,
            'tags':            tags,
            'topic_categories': topic_categories,
            'duration':        duration,
        })
    return pd.DataFrame(rows)


def calculate_search_items_left(expected_total_items, all_items_from_search_responses):
    return expected_total_items - len(all_items_from_search_responses)


def youtube_search(query, max_results, publishedBefore=None, publishedAfter=None):
    youtube = build(YOUTUBE_API_SERVICE_NAME, YOUTUBE_API_VERSION,
                    developerKey=DEVELOPER_KEY)

    all_items_from_search_responses = []
    nextPage_token = None
    expected_total_items = max_results
    search_items_left = calculate_search_items_left(expected_total_items, all_items_from_search_responses)
    is_first_iteration = True
    items_are_available_for_search = True

    while (search_items_left > 0 and items_are_available_for_search) or is_first_iteration:
        is_first_iteration = False

        list_search_response = youtube.search().list(
            q=query,
            part='snippet',
            type='video',
            videoDuration='any',
            maxResults=min(search_items_left, 50),
            videoLicense='creativeCommon',
            publishedBefore=publishedBefore if publishedBefore is not None else None,
            publishedAfter=publishedAfter if publishedAfter is not None else None,
            pageToken=nextPage_token
        ).execute()

        all_items_from_search_responses += list_search_response['items']

        search_items_left = calculate_search_items_left(expected_total_items, all_items_from_search_responses)
        nextPage_token = list_search_response.get('nextPageToken')
        items_are_available_for_search = nextPage_token is not None

    video_ids = get_video_ids(all_items_from_search_responses)
    video_details = get_video_details(youtube, video_ids)
    return create_df(all_items_from_search_responses, video_details)


# Notas sobre campos adicionais da API:
# snippet.categoryId      → categoria do vídeo (mapeada em YOUTUBE_CATEGORY_MAP)
# snippet.tags            → lista de tags do criador
# topicDetails.topicCategories → URLs Wikipedia com os tópicos do vídeo
# contentDetails.duration → duração em ISO 8601 (parseada por parse_duration)
# statistics              → viewCount, likeCount, commentCount
# topicDetails            → topicIds, relevantTopicIds, topicCategories
#   topicCategories interessantes: Sport, Basketball, etc.
#   dá pra filtrar fora categorias absurdas (videogame, TV program, etc.)
