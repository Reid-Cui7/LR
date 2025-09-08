import os

def get_feature_num(file_path):
    if not os.path.exists(file_path):
        return 0
    fp = open(file_path)
    for line in fp:
        item = line.strip().split("=")
        if item[0] == "feature_num":
            return int(item[1])
    return 0