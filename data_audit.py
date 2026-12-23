import json
from collections import Counter
from pathlib import Path

from sklearn.neighbors import NearestNeighbors



"""
    list_images: Finds every photo in a folder

    coordinates_from_paths: Reads UTM east/north from filename
"""
from datasets.transforms import list_images 
from datasets.test_dataset import coordinates_from_paths


report = {}

# ---------- Training Data (GSV_XS) ----------
train_images = list_images("data/gsv_xs/train")

photos_per_place = Counter()   
photos_per_city = Counter()    

for img in train_images:

    """
    img is a Path object, the full location of a file: data/gsv_xs/train/madrid/@583473.21@4511534.89@...@.jpg
        
        - img.name is the last part, the filename: @583473.21@4511534.89@...@.jpg
        - img.parent is the folder that contains the file: data/gsv_xs/train/madrid
        - img.parent.name is the last part of that folder path: madrid
    """

    place_id = img.name.split("@")[-2]   
    city = img.parent.name               
    photos_per_place[place_id] += 1
    photos_per_city[city] += 1

"""
    Counts the places with fewer than 4 photos. 
    These are the ones which are removed from the training.

    --min-images-per-place 4
"""
small_places = 0
for place_id, count in photos_per_place.items():
    if count < 4:
        small_places += 1

report["GSV-XS"] = {
    "images": len(train_images),
    "places": len(photos_per_place),
    "cities": len(photos_per_city),
    "places_with_fewer_than_4_images": small_places,
    "images_per_city": dict(photos_per_city),
}


# ---------- Test sets ----------
def count_queries_without_positive(database_paths, query_paths):
    
    finder = NearestNeighbors()
    
    """
        array([[549123.4, 4182345.1],    # row 0 = photo 0: (east, north) in meters
                [549130.2, 4182350.7],   # row 1 = photo 1
                [551987.0, 4180002.3],   # row 2 = photo 2
                ...])                    # 27,191 rows for SF-XS
    """
    database_UTMs = coordinates_from_paths(database_paths)
    query_UTMs = coordinates_from_paths(query_paths)

    finder.fit(database_UTMs)      

    """
    found = [[0, 1],     query 0: database photos 0 and 1 are within 25 m
             [],         query 1: nothing within 25 m
             [2]]        query 2: database photo 2 is within 25 m
    """
    found = finder.radius_neighbors(
        query_UTMs,
        radius=25,
        return_distance=False
    )


    """
        Count Queries without any correct answer
    """
    count = 0
    for neighbours in found:          
        if len(neighbours) == 0:
            count += 1
    return count


# -------------- Results -------------------------

# (name, database folder, query folder)
test_sets = [  
    ("SF-XS", "data/sf_xs/test/database", "data/sf_xs/test/queries"),
    ("Tokyo-XS", "data/tokyo_xs/test/database", "data/tokyo_xs/test/queries"),
    ("SVOX snow", "data/svox/images/test/gallery", "data/svox/images/test/queries_snow"),
    ("SVOX rain", "data/svox/images/test/gallery", "data/svox/images/test/queries_rain"),
    ("SVOX sun", "data/svox/images/test/gallery", "data/svox/images/test/queries_sun"),
    ("SVOX night", "data/svox/images/test/gallery", "data/svox/images/test/queries_night"),
    ("SVOX overcast", "data/svox/images/test/gallery", "data/svox/images/test/queries_overcast"),
]

for name, database_folder, query_folder in test_sets:
    database = list_images(database_folder)
    queries = list_images(query_folder)
    report[name] = {
        "database_images": len(database),
        "queries": len(queries),
        "queries_without_positive": count_queries_without_positive(database, queries),
    }


Path("results").mkdir(exist_ok=True)
Path("results/data_audit.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))