import numpy as np
from sklearn.cluster import KMeans

def dynamic_gatekeeper(scores, absolute_floor=0.25, similarity_limit=0.1):
   
    scores_arr = np.array(scores).reshape(-1, 1)

    # If the gap between the best and worst score is tiny, don't split them.
    if (max(scores) - min(scores)) < similarity_limit:
      for s in scores:
        if s >= absolute_floor:
          return [True]
        else:
          return [False]

    # We find the two clusters
    km = KMeans(n_clusters=2, n_init=10).fit(scores_arr)
    centers = km.cluster_centers_.flatten()
    
    high_center = max(centers)
    low_center = min(centers)
    
    if high_center < absolute_floor:
        return [False] * len(scores)

    threshold = (high_center + low_center) / 2
    
    return [s >= threshold for s in scores]
