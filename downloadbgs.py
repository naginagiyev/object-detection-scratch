import os
import logging
import warnings
from PIL import Image
from contextlib import contextmanager
from config import dataDir, backgroundsDir
from icrawler.builtin import BingImageCrawler

# context manager to suppress warnings and logging (but keep errors visible)
@contextmanager
def suppress_warnings():
    old_logging_level = logging.root.level
    try:
        logging.root.setLevel(logging.ERROR)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.root.setLevel(old_logging_level)

# create a temporary folder
tempDir = os.path.join(dataDir, "temp")
os.makedirs(tempDir, exist_ok=True)

# the number of images to search per query
num_images = 200

# search terms
searchQueries = [
    "nature landscape", "ocean beach", "desert landscape", "winter snow", "jungle forest",
    "forest trees", "waterfall nature", "city skyline", "street urban", "park outdoor",
    "house interior room", "office workspace", "restaurant indoor", "cafe interior",
    "library books", "clouds sky", "space universe", "abstract painting", "ocean water",
    "river landscape", "scenic background", "palace building", "mountain landscape",
    "beach sunset", "tropical island", "budapest architecture"
]

# for each query get images and save them to temporary folder
fileIndex = 0
totalDownloaded = 0
totalProcessed = 0

for searchQuery in searchQueries:
    # Create a new crawler for each query to reset the counter
    queryCrawler = BingImageCrawler(storage={'root_dir': tempDir})
    
    # Count files before crawling
    files_before = set(os.listdir(tempDir)) if os.path.exists(tempDir) else set()
    
    try:
        with suppress_warnings():
            queryCrawler.crawl(
                keyword=f"{searchQuery}",
                max_num=num_images,
                min_size=(640, 360))
    except Exception as e:
        print(f"\nError crawling '{searchQuery}': {e}")
        continue

    # Count files after crawling
    files_after = set(os.listdir(tempDir)) if os.path.exists(tempDir) else set()
    new_files = files_after - files_before
    totalDownloaded += len(new_files)

    # get the paths of all new crawled images
    downloadedFiles = [
        os.path.join(tempDir, f) for f in new_files
        if os.path.isfile(os.path.join(tempDir, f))
    ]

    # iterate on images and save them in desired format on ./data/backgrounds
    for file_path in downloadedFiles:
        try:
            with Image.open(file_path) as img:
                if img.mode in ('RGBA', 'LA', 'P'):
                    img = img.convert('RGB')

                img_resized = img.resize((640, 360), Image.Resampling.LANCZOS)
                output_path = os.path.join(backgroundsDir, f'bg{fileIndex}.png')
                img_resized.save(output_path, 'PNG')
                fileIndex += 1
                totalProcessed += 1

            os.remove(file_path)
        except Exception as e:
            # Remove corrupted file
            try:
                os.remove(file_path)
            except:
                pass
            continue

# remove temporary folder if empty
try:
    os.rmdir(tempDir)
except:
    # Clean up any remaining files
    for f in os.listdir(tempDir):
        try:
            os.remove(os.path.join(tempDir, f))
        except:
            pass
    try:
        os.rmdir(tempDir)
    except:
        pass