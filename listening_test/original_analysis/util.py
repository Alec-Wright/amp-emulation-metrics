import pandas as pd
import numpy as np
from os.path import join
from scipy.stats import pearsonr, bootstrap
import pwlf

def result_get(test_loc = '../AudioMetricsTest', results_loc = '../WebMushraFiles/Mushra_full_results'):
    metadata_columns = {'Folder Name': str, 'Effect Class': str, 'Effect Type': str, 'Device': str,
                        'Model': str, 'Analog/Digital/SPICE': str, 'clip_id': int, 'Rating': int,
                        'Rate_Start': int, 'Rate_End': int, 'Rate_Length': float}

    # Directory containing listening test results
    #test_loc = 'AudioMetricsTest'

    # Drop participant if they rate: reference < {threshold_rating} in more than {threshold_pct}% of trials
    threshold_rating = 90
    threshold_pct = 15

    # Include Anchors
    inc_anc = True

    # Directory containing listening test results
    df = pd.concat([pd.read_csv(f'{results_loc}/mushra_{x}.csv', dtype=metadata_columns,
                                index_col=False) for x in ['Akulab', 'Edinburgh', 'FAU']])

    # Drop Training trials
    df.drop(df.loc[df['trial_id'].str.contains('Training')].index, inplace=True)
    # Get each participant ID by their e-mail
    participants = df['email'].unique()

    # Filter out participants by reference rating
    filtered_scores = []
    ref_scores = {}
    print(f'{len(df["email"].unique())} Participants in dataset')
    for p in df['email'].unique():
        ref_scores[p] = {'all': df.loc[(df['email'] == p) & (df['rating_stimulus'] == 'reference')].rating_score.values}
        ref_scores[p]['crit'] = np.count_nonzero(ref_scores[p]['all'] < threshold_rating)
        if 100 * ref_scores[p]['crit'] / len(ref_scores[p]['all']) > threshold_pct:
            print(f'remove {p}')
        else:
            filtered_scores.append(df.loc[df['email'] == p])
    remaining = len(filtered_scores)
    print(f'{remaining} participants remaining after removing those rating reference below {threshold_rating}'
          f' in more than {threshold_pct}% of trials')

    # update df to exclude removed participants, remove reference, anc1k, anc2k from results
    df = pd.concat(filtered_scores)
    inc_str = 'reference' if inc_anc else 'reference|anc1k|anc2k'
    # loss_file = 'losses_with_ancs.csv' if inc_anc else 'losses.csv'
    df = df[~df['rating_stimulus'].str.contains(inc_str)]

    # Pivot table so each row is trial_id + rating stimulus, and columns are participant ids
    df_wide = df.pivot(index=["trial_id", "rating_stimulus"], columns=["email"], values="rating_score")
    # Iterate over each trial, loading the pre-computed losses
    for each in range(30):
        ls = pd.read_csv(join(test_loc, f'trial_{each}', 'losses_with_ancs.csv'))
        for stim in ls.iterrows():
            df_wide.loc[(f'trial_{each}',
                         f'C{stim[1].loc["Folder Name"]}-{stim[1].loc["Model"]}-{stim[1].loc["clip_id"]}'),
            stim[1][12:].index] = stim[1][12:]


    return df_wide



def get_bootstrap(dataset, statistic):
    stat_list, low, high = [], [], []
    e = 0
    for n in range(dataset.shape[0]):
        #ro = dataset.iloc[n]
        rates = dataset[n, :]
        stat_list.append(statistic(rates))
        conf_bs = bootstrap((rates,), statistic, confidence_level=0.95)
        if np.isnan(conf_bs.confidence_interval.low) or np.isnan(conf_bs.confidence_interval.high):
            e+=1
            conf_bs = bootstrap((rates + np.random.normal(0, 1e-9, 23),), statistic, confidence_level=0.95)
            low.append(np.round(conf_bs.confidence_interval.low))
            high.append(np.round(conf_bs.confidence_interval.high))
        else:
            low.append(conf_bs.confidence_interval.low)
            high.append(conf_bs.confidence_interval.high)

    print(e)
    return np.array(stat_list), np.array(low), np.array(high)


def fit_piecewise(x_train, ratings, pieces=2):
    # Force line to saturate
    x_c = [x_train.min(), np.sort(x_train)[1]]
    y_c = [100, 100]

    # Create and fit piecewise model
    my_pwlf_ = pwlf.PiecewiseLinFit(x_train, ratings)
    res = my_pwlf_.fit(pieces, x_c, y_c)

    return my_pwlf_