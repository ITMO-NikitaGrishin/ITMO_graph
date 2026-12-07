"""Признаки направленных пар только из событий до cutoff_day."""
import numpy as np
import pandas as pd
from scipy import sparse

FEATURES = ['src_actions','dst_received','src_partners','dst_partners',
            'pair_count','reverse_count','pair_recent','reverse_recent',
            'src_recent','dst_recent','pair_age','src_age','dst_age',
            'common_out','common_in','two_hop']

def pair_features(history, pairs):
    """Для каждой группы запросов фильтруем историю строго по моменту прогноза."""
    output = pd.DataFrame(index=pairs.index, columns=FEATURES, dtype=float)
    n = int(max(history.src.max(), history.dst.max(), pairs.src.max(), pairs.dst.max())) + 1
    for cutoff, query in pairs.groupby('cutoff_day', sort=False):
        past = history[history.day < cutoff]
        recent = past[past.day >= cutoff-30]
        u, v = query.src.to_numpy(), query.dst.to_numpy()
        keys = u*n+v
        def node_stat(frame, col, kind='size'):
            return frame.groupby(col).size() if kind=='size' else frame.groupby(col).day.max()
        def lookup(series, ids, default=0):
            return series.reindex(ids, fill_value=default).to_numpy(dtype=float)
        def pair_stat(frame, kind='size'):
            k = frame.src.to_numpy()*n+frame.dst.to_numpy()
            return pd.Series(frame.day.to_numpy(), index=k).groupby(level=0).agg(kind if kind=='max' else 'size')
        counts, last = pair_stat(past), pair_stat(past, 'max')
        rc = pair_stat(recent)
        adjacency = sparse.coo_matrix((np.ones(len(past)), (past.src, past.dst)), shape=(n,n)).tocsr()
        adjacency.data[:] = 1
        incoming = adjacency.T.tocsr()
        values = [lookup(node_stat(past,'src'),u),lookup(node_stat(past,'dst'),v),
                  np.asarray(adjacency.getnnz(axis=1))[u],np.asarray(incoming.getnnz(axis=1))[v],
                  lookup(counts,keys),lookup(counts,v*n+u),lookup(rc,keys),lookup(rc,v*n+u),
                  lookup(node_stat(recent,'src'),u),lookup(node_stat(recent,'dst'),v),
                  cutoff-lookup(last,keys,cutoff-3650),
                  cutoff-lookup(node_stat(past,'src','max'),u,cutoff-3650),
                  cutoff-lookup(node_stat(past,'dst','max'),v,cutoff-3650),
                  np.asarray(adjacency[u].multiply(adjacency[v]).sum(axis=1)).ravel(),
                  np.asarray(incoming[u].multiply(incoming[v]).sum(axis=1)).ravel(),
                  np.asarray(adjacency[u].multiply(incoming[v]).sum(axis=1)).ravel()]
        output.loc[query.index] = np.column_stack(values)
    assert np.isfinite(output.to_numpy()).all()
    return output
