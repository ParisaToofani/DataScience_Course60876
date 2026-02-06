import pandas as pd
from os.path import join as oj


def load_dates_data(path='data'):
    ''' 
    Load the dates data

    Parameters
    ----------
    path : str
        The path to the data directory

    Returns
    -------
    df : pd.DataFrame
        Dataframe containing the epoch information with three columns: 
        'epoch number', 'date', 'day'
    '''
    epoch_nums = pd.read_csv(
        oj(path, 'sonoma-dates-epochNums.txt'), sep=' ', header=None
    ).T
    epoch_nums.columns = ['number']

    epoch_dates = pd.read_csv(
        oj(path, 'sonoma-dates-epochDates.txt'), sep="'\\s+", header=None, engine='python'
    ).T
    epoch_dates.columns = ['date']
    epoch_dates['date'] = epoch_dates['date'].str.replace("'", "")
    
    epoch_days = pd.read_csv(
        oj(path, 'sonoma-dates-epochDays.txt'), sep=' ', header=None
    ).T
    epoch_days.columns = ['day']
    
    epoch_data = pd.concat([epoch_nums, epoch_dates, epoch_days], axis=1)
    return epoch_data


def load_redwood_data(path='data', source='all'):
    ''' 
    Load the redwood data

    Parameters
    ----------
    path : str
        The path to the data directory
    source : str
        The source of the data. Can be 'all', 'log', or 'net'

    Returns
    -------
    df : pd.DataFrame
        Dataframe containing the redwood data
    '''
    assert source in ['all', 'log', 'net'], 'source must be one of "all", "log", or "net"'
    redwood_data = pd.read_csv(oj(path, f'sonoma-data-{source}.csv'))
    redwood_data.columns = redwood_data.columns.str.strip()  # Remove any leading/trailing spaces
    return redwood_data


def load_mote_location_data(path='data', fname='mote-location-data.txt'):
    """
    Load mote locations from the provided text file.

    Returns a DataFrame with columns:
    nodeid, height_m, direction, dist_m, tree_pos (edge/interior)
    """
    fpath = oj(path, fname)

    # The file can contain a header line and sometimes stray lines;
    # parse robustly by reading lines and keeping only valid 5-field rows.
    rows = []
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            # keep only lines like: ID Height Direc Dist Tree
            if len(parts) != 5:
                continue
            if parts[0].lower() == "id":
                continue
            try:
                nodeid = int(parts[0])
                height = float(parts[1])
                direction = parts[2]
                dist = float(parts[3])
                tree_pos = parts[4]
            except ValueError:
                continue
            rows.append((nodeid, height, direction, dist, tree_pos))

    mote = pd.DataFrame(rows, columns=["nodeid", "height_m", "direction", "dist_m", "tree_pos"])
    return mote


def load_lab1_data(path='data', source='net'):
    """
    Convenience wrapper used by the template notebook.

    Returns:
    redwood_net, redwood_log, mote_locs, dates
    """
    dates = load_dates_data(path=path)
    redwood_net = load_redwood_data(path=path, source='net')
    redwood_log = load_redwood_data(path=path, source='log')
    mote_locs = load_mote_location_data(path=path)
    return redwood_net, redwood_log, mote_locs, dates