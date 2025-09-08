import numpy as np
from sklearn.linear_model import LogisticRegressionCV as lrcv
import joblib
from get_feature_num import get_feature_num


def train_lr_model(train_file, model_coef, model_file, feature_num_file):
    total_feature_num = get_feature_num(feature_num_file)
    print("total feature num is : %d" % total_feature_num)
    train_label = np.genfromtxt(train_file, dtype=np.int32, delimiter=",", usecols=-1)
    feature_list = range(total_feature_num)
    train_feature = np.genfromtxt(train_file, dtype=np.int32, delimiter=",", usecols=feature_list)
    lr_cf = lrcv(Cs=[1], penalty="l2", tol=0.0001, max_iter=500, cv=5, scoring="roc_auc").fit(train_feature, train_label)
    scores = lr_cf.scores_[1]
    print(scores)
    print("diff:%s" % (",".join([str(item) for item in scores.mean(axis=0)])))
    print("accuracy:%s (+-%0.2f)" % (scores.mean(), scores.std() * 2))
    coef = lr_cf.coef_[0]
    intercept = lr_cf.intercept_[0]
    fw = open(model_coef, "w+")
    fw.write(",".join([str(item) for item in coef]))
    fw.write(",")
    fw.write(str(intercept))
    fw.close()
    joblib.dump(lr_cf, model_file)

if __name__ == "__main__":
    train_lr_model("./data/train_file", "./data/lr_coef", "./data/lr_model_file", "./data/feature_num")
