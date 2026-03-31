import joblib, shap, numpy as np, os
d=os.path.join('backend', 'models')
clf=joblib.load(os.path.join(d, 'xgb_model.joblib'))
ex=shap.TreeExplainer(clf)
X=np.zeros((1, 28))
sv=ex.shap_values(X)
print("TYPE:", type(sv))
if hasattr(sv, 'shape'):
    print("SHAPE:", sv.shape)
else:
    print("LEN:", len(sv))
