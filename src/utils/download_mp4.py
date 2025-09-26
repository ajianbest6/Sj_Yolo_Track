# 下载官方 .mp4 素材
from supervision.assets import download_assets, VideoAssets

video_name = download_assets(VideoAssets.PEOPLE_WALKING)
print(video_name)
