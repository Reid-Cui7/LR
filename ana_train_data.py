import pandas as pd
import numpy as np
import sys
import os
BASE_DIR = os.path.dirname(__file__)
PRJ_DIR = os.path.abspath(os.path.join(BASE_DIR, "."))
sys.path.append(PRJ_DIR)


def get_input(input_train_file, input_test_file):
    dtype_dict = {
        "age": np.int32,
        "education-num": np.int32,
        "capital-gain": np.int32,
        "captial-loss": np.int32,
        "hours-per-week": np.int32
    }
    use_list = [i for i in range(15)]
    use_list.pop(2)
    train_data_df = pd.read_csv(input_train_file, sep=",", header=0, dtype=dtype_dict, na_values="?", usecols=use_list)
    train_data_df = train_data_df.dropna(axis=0, how='any')
    test_data_df = pd.read_csv(input_test_file, sep=",", header=0, dtype=dtype_dict, na_values="?", usecols=use_list)
    test_data_df = test_data_df.dropna(axis=0, how='any')

    return train_data_df, test_data_df

def label_trans(x):
    if x == "<=50K":
        return "0"
    if x == ">50K":
        return "1"
    return "0"

def process_label_feature(label_feature_str, df_in):
    df_in.loc[:, label_feature_str] = df_in.loc[:, label_feature_str].apply(label_trans)

def dict_trans(dict_in):
    output_dict = {}
    index = 0
    for comb in sorted(dict_in.items(), key=lambda x: x[1], reverse=True):
        output_dict[comb[0]] = index
        index += 1
    return output_dict 

def dis_to_feature(x, feature_dict):
    output_list = [0] * len(feature_dict)
    if x not in feature_dict:
        return ",".join([str(item) for item in output_list])
    index = feature_dict[x]
    output_list[index] = 1
    return ",".join([str(item) for item in output_list])

def process_dis_feature(feature_str, df_train, df_test):
    origin_dict = df_train.loc[:, feature_str].value_counts().to_dict()
    feature_dict = dict_trans(origin_dict)
    df_train.loc[:, feature_str] = df_train.loc[:, feature_str].apply(dis_to_feature, args=(feature_dict,))
    df_test.loc[:, feature_str] = df_test.loc[:, feature_str].apply(dis_to_feature, args=(feature_dict,))
    return len(feature_dict)

def list_trans(input_dict):
    """
    input_dict:{'count': 30162.0, 'std': 13.134664776855985, 'min': 17.0, 'max': 90.0, '50%': 37.0,
                '25%': 28.0, '75%': 47.0, 'mean': 38.437901995888865}
    """
    output_list = [0] * 5
    key_list = ["min", "25%", "50%", "75%", "max"]
    for index in range(len(key_list)):
        fix_key = key_list[index]
        if fix_key not in input_dict:
            print("error key:{}".format(fix_key))
            sys.exit(1)
        output_list[index] = input_dict[fix_key]
    return output_list

def con_to_feature(x, feature_list):
    feature_len = len(feature_list) - 1
    result = [0] * feature_len
    for index in range(feature_len):
        if x >= feature_list[index] and x <= feature_list[index + 1]:
            result[index] = 1
            return ",".join([str(item) for item in result])
    return ",".join([str(item) for item in result])

def process_con_feature(feature_str, df_train, df_test):
    origin_dict = df_train.loc[:, feature_str].describe().to_dict()
    feature_list = list_trans(origin_dict)
    df_train.loc[:, feature_str] = df_train.loc[:, feature_str].apply(con_to_feature, args=(feature_list,))
    df_test.loc[:, feature_str] = df_test.loc[:, feature_str].apply(con_to_feature, args=(feature_list,))
    return len(feature_list) - 1

def process_con_feature(feature_str, df_train, df_test, n_bins=10, strategy='quantile'):
    if strategy == 'quantile':
        _, bins = pd.qcut(df_train[feature_str], q=n_bins, duplicates='drop', retbins=True)
        feature_list = bins.tolist()
    elif strategy == 'width':
        bins = np.linspace(df_train[feature_str].min(), df_train[feature_str].max(), n_bins + 1)
        feature_list = bins.tolist()
    else:
        origin_dict = df_train.loc[:, feature_str].describe().to_dict()
        feature_list = list_trans(origin_dict)
    df_train.loc[:, feature_str] = df_train.loc[:, feature_str].apply(con_to_feature, args=(feature_list,))
    df_test.loc[:, feature_str] = df_test.loc[:, feature_str].apply(con_to_feature, args=(feature_list,))
    return len(feature_list) - 1

def add(str_one, str_two):
    list_one = str_one.split(",")
    list_two = str_two.split(",")
    list_one_len = len(list_one)
    list_two_len = len(list_two)
    result_list = [0] * (list_one_len * list_two_len)
    try:
        index_one = list_one.index("1")
    except:
        index_one = 0
    try:
        index_two = list_two.index("1")
    except:
        index_two = 0
    # 特征交叉比如A [0, 1, 0] B [0, 1] 交叉展开
    # A0B0 A0B1 A1B0 A1B1 A2B0 A2B1 本例应该是A1B1 
    # 用A索引位置乘以B的长度加上B的索引位置
    result_list[index_one * list_two_len + index_two] = 1
    return ",".join([str(item) for item in result_list])

def combine_feature(feature_one, feature_two, new_feature, train_data_df, test_data_df, feature_num_dict):
    if feature_one not in feature_num_dict:
        print("error feature_one:{}".format(feature_one))
        sys.exit(1)
    if feature_two not in feature_num_dict:
        print("error feature_two:{}".format(feature_two))
        sys.exit(1)
    train_data_df[new_feature] = train_data_df.apply(lambda row: add(row[feature_one], row[feature_two]), axis=1)
    test_data_df[new_feature] = test_data_df.apply(lambda row: add(row[feature_one], row[feature_two]), axis=1)
    return feature_num_dict[feature_one] * feature_num_dict[feature_two]

def output_file(df_in, out_file):
    fw = open(out_file, "w+")
    for row_index in df_in.index:
        outline = ",".join([str(item) for item in df_in.loc[row_index].values])
        fw.write(outline + "\n")
    fw.close()

def ana_train_data(input_train_data, input_test_data, out_train_file, out_test_file, feature_num_file):
    train_data_df, test_data_df = get_input(input_train_data, input_test_data)
    label_feature_str = "label"
    dis_feature_list = ["workclass", "education", "marital-status", "occupation",
                        "relationship", "race", "sex", "native-country"]
    con_feature_list = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    index_list = ['age', 'workclass', 'education', 'education-num', 'marital-status', 'occupation',
                        'relationship', 'race', 'sex', 'capital-gain', 'capital-loss', 'hours-per-week', 'native-country']
    process_label_feature(label_feature_str, train_data_df)
    process_label_feature(label_feature_str, test_data_df)
    dis_feature_num = 0
    con_feature_num = 0
    feature_num_dict = {}
    for dis_feature in dis_feature_list:
        tmp_feature_num = process_dis_feature(dis_feature, train_data_df, test_data_df)
        dis_feature_num += tmp_feature_num
        feature_num_dict[dis_feature] = tmp_feature_num
    for con_feature in con_feature_list:
        tmp_feature_num = process_con_feature(con_feature, train_data_df, test_data_df)
        # tmp_feature_num = process_con_feature(con_feature, train_data_df, test_data_df, n_bins=10, strategy="quantile")
        con_feature_num += tmp_feature_num
        feature_num_dict[con_feature] = tmp_feature_num
    
    print(dis_feature_num)
    print(con_feature_num)

    new_feature_len = combine_feature("age", "capital-gain", "age_gain", train_data_df, test_data_df, feature_num_dict)
    new_feature_len_two = combine_feature("capital-gain", "capital-loss", "loss_gain", train_data_df, test_data_df, feature_num_dict)

    print(new_feature_len)
    print(new_feature_len_two)

    train_data_df = train_data_df.reindex(columns=index_list + ["age_gain", "loss_gain", "label"])
    test_data_df = test_data_df.reindex(columns=index_list + ["age_gain", "loss_gain", "label"])

    output_file(train_data_df, out_train_file)
    output_file(test_data_df, out_test_file)
    fw = open(feature_num_file, "w+")
    fw.write("feature_num=" + str(dis_feature_num + con_feature_num + new_feature_len + new_feature_len_two))
    fw.close()

    return train_data_df, test_data_df


if __name__ == "__main__":
    ana_train_data("./data/train.txt",
                "./data/test.txt",
                "./data/train_file",
                "./data/test_file",
                "./data/feature_num")