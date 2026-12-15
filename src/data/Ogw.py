#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import os
import re
import h5py
import glob
import tqdm

import numpy as np 
import pandas as pd

import tools

from .GWDataset import GWDataset
from .Geometry import Geometry


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
OGW_DS              = "OGW-2" 
OGW_FILES_PREFIX    = "pc_f"
OGW_FILES_SUFIX     = "kHz"
OGW_FILES_EXTENSION = ".h5"
OGW_FILES           = []

PLATE_SIZE_MM = (500.0, 500.0)

TRANSDUCER_COORDS = {1  : (450, 470),
                     2  : (370, 470),
                     3  : (290, 470),
                     4  : (210, 470),
                     5  : (130, 470),
                     6  : (50,  470),
                     7  : (450, 30),
                     8  : (370, 30),
                     9  : (290, 30),
                     10 : (210, 30),
                     11 : (130, 30),
                     12 : (50,  30)}

DAMAGE_COORDS = {1  : (50, 415),  2  : (65, 415),  3  : (50, 400),  4  : (65, 400),
                 5  : (250, 427), 6  : (265, 427), 7  : (250, 412), 8  : (265, 412),
                 9  : (180, 345), 10 : (195, 345), 11 : (180, 330), 12 : (195, 330),
                 13 : (320, 275), 14 : (335, 275), 15 : (320, 260), 16 : (335, 260),
                 17 : (130, 195), 18 : (145, 195), 19 : (130, 180), 20 : (145, 180),
                 21 : (435, 205), 22 : (450, 205), 23 : (435, 190), 24 : (450, 190),
                 25 : (250, 90),  26 : (265, 90),  27 : (250, 75),  28 : (265, 75)}


#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def OGW_load(nb_cycles     : int  = None,
             freq_khz      : int  = 100,
             channels      : int | list[int] = None,
             dir_path      : str  = None,
             subset        : str  = OGW_DS,
             damage_states : list = None,
             crop          : tuple = None,
             block_size    : int  = 10,
             temp_range    : tuple = None) -> GWDataset:

    """
    Load Open Guided Waves dataset as a raw GWDataset.
    
    Signals are returned unscaled : normalization must be fitted on the train set, after the split.

    Damage state :
        healthy -- 'udam' 
        dameged -- 'dam_Dxx'
                   
    Expected layout : 
    
        - one folder per state
            |_ <dir_path>_udam/ 
            |_ <dir_path>_dam_D04/
            |_ <dir_path>_dam_D06/
            |_ ...

        - one folder per cycle
            |_<dir_path><timestamp>_baseline_1/
            |_<dir_path><timestamp>_baseline_2/
            |_ <dir_path><timestamp>_D1/
            |_ <dir_path><timestamp>_D2/
            |_ ...

    Args
    ----------
    nb_cycles     : number of cycles to load per damage state -- defaults : nb_cycles = None
                    if nb_cycles = None -> all the cycles are load

    freq_khz      : (int) excitation frequency to keep -- defaults : freq_khz = 100
    channels      : (int) actuator-receiver paths indexes (0-65) -- defaults : channels = None
    dir_path      : (str) path to the data directory -- defaults : dir_path = None 
                    if dir_path = None -> set to OGW_DS
    subset        : (str) OGW sub-dataset to load --> folder inside `dir_path` -- defaults subset = OGW_DS
                    e.g. "OGW-2", "OGW_CFRP_Temperature"

    damage_states : (list) damage positions to load -- defaults : damage_states = None
                    if damage_states = None -> set to D04, D12, D16, D24

    block_size    : (int) number of consecutive cycles per group
                    consecutive cycles are almost identical, so they must stay in the same split

    temp_range    : (tuple) (T_min, T_max) in °C -- only the measurements with T_min <= T <= T_max are kept
                    (healthy and damaged) -- defaults None (every temperature)
                    e.g. (20, 22) : quasi-constant conditions, as in methods that ignore the temperature

    Returns:
    ----------
    raw_dataset : GWDataset oject containing 
    
        X      : signals of the selected path -- shape (n_signals, signal_length)
        y      : signal's labels
                    - 0 = healthy (damage tag == 0)
                    - 1 = damaged (damage tag > 0)

        groups : acquisition block of each signal, chronological ids (0 = oldest)
                    ids restart at 0 in each file, then are shifted to be unique across files

        meta   : signal's metadata, one row per signal -- columns : file, damage, weather, temperature

    Notes
    ----------
    A missing damage state folder is skipped (a message is printed).
    splits() needs at least 2 groups per class : lower block_size if the split fails.
    """

    #---------------------------------------------
    if dir_path is None or not os.path.isdir(dir_path):
        raise FileNotFoundError(f"[OGW] directory not found : {dir_path}")

    subset_dir = os.path.join(dir_path, subset)

    if not os.path.isdir(subset_dir):
        available = sorted(d for d in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, d)))
        raise FileNotFoundError(f"[OGW] sub-dataset '{subset}' not found in {dir_path} (available : {available})")

    #-------------------------
    next_group_id         = 0
    (X, y, groups, metas) = ([], [], [], [])
    (positions, pairs, fs) = ([], None, None)

    states = list_states(subset_dir, damage_states)

    for (state, label, subdirs) in states:

        (M, df) = load_state(state_dir = os.path.join(subset_dir, state), 
                             nb_cycles = nb_cycles,
                             freq_khz  = freq_khz, 
                             channels  = channels,
                             subdirs   = subdirs)

        #---------------
        if df is None:
            continue

        #---------------
        if temp_range is not None:

            keep = df["temperature"].between(float(temp_range[0]), float(temp_range[1])).to_numpy()
            print(f"[OGW] {state} : {int(keep.sum())}/{len(keep)} measurements in [{temp_range[0]} ; {temp_range[1]}] °C")

            if not keep.any():
                continue

            (M, df) = (M[keep], df[keep].reset_index(drop=True))

        #---------------
        if crop is not None:
            M = M[..., crop[0]:crop[1]]

        local_group_id = df["cycle_index"].to_numpy() // block_size

        X.append(M)
        y.append(np.full(len(M), label))
        positions.append(np.tile(damage_position(state, label), (len(M), 1)))

        groups.append(next_group_id + local_group_id)
        next_group_id += local_group_id.max() + 1

        #--------------- (actuator, sensor) of each channel -- same for every state
        if pairs is None:
            pairs = channel_pairs(df)
            fs    = float(df["fs"].iloc[0])

        metas.append(df.drop(columns=["catch", "pitch", "channels"], errors="ignore"))

    #-------------------------
    if not X or not (np.concatenate(y) == 0).any():
        raise RuntimeError("no healthy (udam) OGW data found")

    raw_dataset = GWDataset(name      = subset,
                            X         = np.vstack(X),
                            y         = np.concatenate(y),
                            groups    = np.concatenate(groups),
                            meta      = pd.concat(metas, ignore_index=True),
                            positions = np.vstack(positions),
                            geometry  = Geometry(size=PLATE_SIZE_MM, transducers=TRANSDUCER_COORDS, pairs=pairs),
                            fs        = fs)
    
    return raw_dataset

#================================================================================#
def damage_position(state: str, label: int) -> np.ndarray:

    """
    Position (x, y) in mm of the reversible damage of a state folder : 'dam_D04' | 'D4' -> DAMAGE_COORDS[4]
    NaN for healthy states or unknown positions
    """

    #---------------------------------------------
    match = re.search(r"D(\d+)", state)

    if (label == 0) or (match is None) or (int(match.group(1)) not in DAMAGE_COORDS):
        return np.array([np.nan, np.nan])

    return np.asarray(DAMAGE_COORDS[int(match.group(1))], dtype=float)

#================================================================================#
def channel_pairs(df: pd.DataFrame) -> list[tuple]:

    """
    (actuator, sensor) transducer ids (T1 = 1) of each loaded channel, in the order of X
    The HDF5 files store zero-based indices (T1 = 0)
    """

    #---------------------------------------------
    if "channel_pair" in df:
        raw = df["channel_pair"].iloc[0]

    elif "channels" in df:
        raw = np.asarray(df["channels"].iloc[0])

    else:
        return []

    return [(int(a) + 1, int(s) + 1) for (a, s) in raw]

#================================================================================#
def list_states(subset_dir : str, damage_states : list = None) -> list[tuple]:

    """
    List the damage states of an OGW sub-dataset, whatever its folder layout :

        - nested (OGW-2, OGW_CFRP_Temperature) : one folder per state, timestamped cycles inside
              <subset_dir>/udam/<timestamp>/pc_f40kHz.h5
              <subset_dir>/dam_D04/<timestamp>/pc_f40kHz.h5

        - flat (OGW-1) : every measurement folder directly in subset_dir, state names
              <subset_dir>/20180604T184524_baseline_4/pc_f40kHz.h5
              <subset_dir>/20180605T083932_D1/pc_f40kHz.h5

    Args
    ----------
    subset_dir    : (str) sub-dataset directory
    damage_states : (list) damaged states to keep, e.g. ["D12", "D16"] or ["D1", "D2"]
                    "D04" and "D4" are equivalent -- None -> nested : D04, D12, D16, D24 | flat : all

    Returns
    ----------
    states : (list) list of all states in OGW sub-dataset as : (state_name, label, subdirs)
    """

    #---------------------------------------------
    if damage_states is None : 
        wanted = None  
    else :
        wanted = {int(str(d).upper().lstrip("D")) for d in damage_states}

    #-------------------- NESTED LAYOUT --------------------# 
    if os.path.isdir(os.path.join(subset_dir, "udam")):

        healthy_dirs = []

        for dir in glob.glob(os.path.join(subset_dir, "udam", "*")):
            if os.path.isdir(dir):
                healthy_dirs.append(dir)

        healthy_dirs = sorted(healthy_dirs)
        healthy = [("udam", 0, healthy_dirs)]  

        #--------------------
        damaged = []
        wanted  = (wanted) or ({4, 12, 16, 24})
    
        for dam in sorted(wanted):

            dam_str      = f"dam_D{dam:02d}"
            damaged_dirs = []

            for dir in glob.glob(os.path.join(subset_dir, dam_str, "*")) : 
                if os.path.isdir(dir):
                    damaged_dirs.append(dir)
                    
            damaged_dirs = sorted(damaged_dirs)

            if not damaged_dirs:
                print(f"[OGW] state not found or empty, skipped : {os.path.join(subset_dir, dam_str)}")

            damaged.append((dam_str, 1, damaged_dirs))

        return healthy + damaged

    #--------------------- FLAT LAYOUT ---------------------# 
    by_state     = {}
    FLAT_PATTERN = re.compile(r"^\d{8}T\d{6}_(baseline|D\d+)")

    #--------------------
    for dir in sorted(glob.glob(os.path.join(subset_dir, "*"))):

        match = FLAT_PATTERN.match(os.path.basename(dir))

        if(os.path.isdir(dir) and match):
            by_state.setdefault(match.group(1), []).append(dir)

    if not by_state:
        raise FileNotFoundError(f"[OGW] no 'udam' folder and no '<timestamp>_baseline|Dxx' folder in {subset_dir}")

    #--------------------
    healthy = [("baseline", 0, by_state.pop("baseline", []))]

    damaged = []
    for (s, dirs) in sorted(by_state.items(), key=lambda kv : int(kv[0][1:])) :
                            
        if (wanted is None) or (int(s[1:]) in wanted):
            damaged.append((s, 1, dirs))
               
    return healthy + damaged

#================================================================================#
def load_state(state_dir : str, 
               nb_cycles : int = 1, 
               freq_khz  : int = 40, 
               channels  : int |list[int] = None,
               subdirs   : list = None):

    """
    Load the OGW dataset for ONE state (healthy or damaged) and return
    the waveform matrix (n_measurements, n_samples) for ONE actuator-receiver path

    Args
    ----------
    state_dir : Path to the damage state directory
    nb_cycles : Number of cycles to load (None -> all)
    freq_khz  : Frequency in kHz to filter the data
    channels  : Actuator-receiver path index (0..65) to filter the data

    Returns:
    ----------
    tuple : (matrix, DataFrame)
    """

    #---------------------------------------------
    if subdirs is None and not os.path.isdir(state_dir):
        print(f"[OGW] state not found, skipped : {state_dir}")
        return(None, None)
    
    cycles = load_cycles(state_dir = state_dir, 
                         n_cycles  = nb_cycles, 
                         freqs     = [freq_khz],
                         channels  = channels,
                         subdirs   = subdirs)
    
    df = concat_cycles(cycles)

    #-------------------------
    if df.empty:
        return(None, None)
    
    return stack_waveforms(df, channels, "catch"), df

#================================================================================#
def load_cycles(state_dir    : str,
                n_cycles     : int  = -1,
                freqs        : list = None,
                channels     : int | list[int] = None,
                keep_signals : bool = True,
                keep_pitch   : bool = False,
                subdirs      : list = None) -> dict:
    
    """
    Look through the timestamped folders (cycles) of ONE damage state of the OGW
    temperature dataset and store each measurement into pandas DataFrames.
 
    Folder layout expected :
 
        state_dir/                         <- e.g OGW_CFRP_Temperature_udam/
            20181213T095826/               <- timestamped folder = one acquisition
                pc_f40kHz.h5               <- one file per excitation frequency
                pc_f60kHz.h5
                ...
            20181213T100112/
                pc_f40kHz.h5            
                pc_f60kHz.h5
                ...
 
    Args
    ----------
    state_dir    : path to one damage-state directory (udam or dam_Dxx)
    n_cycles     : number of timestamped folders to load -- defaults n_cycles = 1 
                   if nb_cycles > 0 or None -> loads all cycles

    freqs        : list of frequencies in kHz to keep --  defauts freqs = None
                   if freqs = None -> all freq are kept
    
    channels     : paths indexes 0 - 65 -- defaults = 0

    keep_signals : store the 'catch' waveform(s) in the DataFrame -- defualt keep_signals = True 
    keep_pitch   : also store the reference 'pitch' waveform(s) -- defaults keep_pitch = False 
 
    Returns
    ----------
    cycles : dict { timestamp_str : DataFrame }
                - one DataFrame per cycle, 
                - one row per frequency file

             columns : 
             (metadata) damage_state, cycle_index, timestamp, freq_khz,
             temperature, temp_probe1/2, temp_chamber, humidity, fs,
             signal_freq, burst_cycles, n_paths, n_samples, file
             (+ signals) catch [, pitch] [, channels | channel_pair]
    """
 
    #---------------------------------------------
    damage_state = os.path.basename(os.path.normpath(state_dir))    

    if subdirs is None:

        if not os.path.isdir(state_dir):
            raise NotADirectoryError(f"state_dir not found : {state_dir}")

        subdirs = tools.sort_timestamp_data(state_dir=state_dir, n_cycles=n_cycles)

    else:
        subdirs = sorted(subdirs)[:n_cycles] if (n_cycles is not None and n_cycles > 0) else sorted(subdirs)
    
    #------------------------------
    cycles = {} 
    pbar   = tqdm.tqdm(subdirs, desc=f"Loading OGW {damage_state} cycles", unit="cycle")

    for cyc_idx, sub in enumerate(pbar):

        rows     = []
        ts_name  = os.path.basename(sub)[:15]
        h5_files = sorted(glob.glob(os.path.join(sub, "*.h5")))

        #------------------------------
        for fp in h5_files:
 
            freq_match = re.search(r"f(\d+)kHz", os.path.basename(fp))
            freq_khz   = int(freq_match.group(1)) if freq_match else np.nan
 
            if (freqs is not None) and (freq_khz not in freqs):
                continue
 
            #---------------
            with h5py.File(fp, "r") as f:
 
                catch  = f["pitchcatch/catch"][:]
                chans  = f["command/pitchcatch/channels"][:]
                fs     = float(f["command/pitchcatch/sampling_frequency"][0])
                fc     = float(f["command/pitchcatch/signal_frequency"][0])
                nburst = int(f["command/pitchcatch/signal_cycles"][0])
                T_vals = np.asarray(f["Temperature/values"][:], dtype=float) if "Temperature/values" in f else np.array([])
 
                hum    = float(f["CTC/Humidity"][0])     if "CTC/Humidity"    in f else np.nan
                T_cham = float(f["CTC/Temperature"][0])  if "CTC/Temperature" in f else np.nan
 
                pitch  = f["pitchcatch/pitch"][:] if keep_pitch else None
 
            (n_paths, n_samples) = catch.shape
 
            #---------------
            row = {
                "damage_state" : damage_state,
                "cycle_index"  : cyc_idx,
                "timestamp"    : ts_name,
                "freq_khz"     : freq_khz,
                "temperature"  : float(np.mean(T_vals)) if T_vals.size > 0 else np.nan,
                "temp_probe1"  : float(T_vals[0]) if T_vals.size > 0 else np.nan,
                "temp_probe2"  : float(T_vals[1]) if T_vals.size > 1 else np.nan,
                "temp_chamber" : T_cham,
                "humidity"     : hum,
                "fs"           : fs,
                "signal_freq"  : fc,
                "burst_cycles" : nburst,
                "n_paths"      : n_paths,
                "n_samples"    : n_samples,
                "file"         : fp,
            }
 
            #---------------
            if keep_signals:

                if channels is None:

                    row["catch"]    = catch
                    row["channels"] = chans

                    if keep_pitch:
                        row["pitch"] = pitch

                else:

                    ch = np.atleast_1d(channels)

                    row["catch"]        = catch[ch]
                    row["channel_pair"] = [tuple(int(x) for x in chans[c]) for c in ch]

                    if keep_pitch:
                        row["pitch"] = pitch[ch]
 
            rows.append(row)
 
        #------------------------------ 
        df = pd.DataFrame(rows)
        if "freq_khz" in df:
            df = df.sort_values("freq_khz").reset_index(drop=True)
 
        cycles[ts_name] = df
 
    pbar.close()
 
    return cycles

#================================================================================#
def concat_cycles(cycles: dict) -> pd.DataFrame:
 
    """
    Merge the per-cycle DataFrames returned by OGW_load() into a single
    tidy DataFrame (one row per file). 
    Convenient for a temperature sweep or to feed the validation block.
 
    Args
    ----------
    cycles : dict {timestamp : DataFrame} from load_cycles()
 
    Returns
    ----------
    df : (pd.DataFrame) concatenated DataFrame, chronologically ordered
    """
 
    #---------------------------------------------
    if not cycles:
        return pd.DataFrame()
 
    df = pd.concat(cycles.values(), ignore_index=True)

    return df.sort_values(["timestamp", "freq_khz"]).reset_index(drop=True)

#================================================================================#
def stack_waveforms(df         : pd.DataFrame, 
                    channels   : int | list[int] = 0, 
                    signal_col : str = "catch") -> np.ndarray:

    """
    Stack the waveforms stored in `df[signal_col]` into a (n_measurements, n_samples) array,
    keeping ONE actuator-receiver path.

    Each cell holds either : 
        - the full array (n_paths, n_samples) -- loaded with channel=None
        - or a single path (n_samples,) already selected at loading (channel=<int>).

    Args
    ----------
    df         : (pd.DataFrame) DataFrame from OGW_load()[ts] or concat_cycles()
    channels   : (int | list[int]) 
    signal_col : (str) 'catch' (received) or 'pitch' (reference)

    Returns
    ----------
    waveforms : (np.ndarray) waveforms of `df[signal_col] for one actuator-receiver path
    """

    #---------------------------------------------
    if channels is None:
      return np.stack([np.atleast_2d(np.asarray(c)) for c in df[signal_col].values])
    
    if df["freq_khz"].nunique() > 1:
        raise ValueError(f"several frequencies in df : {sorted(df['freq_khz'].unique())} -- filter first")

    channels = np.atleast_1d(channels)
    sigs     = []

    #--------------------
    for (i, cell) in enumerate(df[signal_col].values):

        arr = np.atleast_2d(np.asarray(cell))

        if arr.shape[0] != len(channels):              
            arr = arr[channels]

        sigs.append(arr)

    #--------------------
    if len({s.shape for s in sigs}) > 1:
        raise ValueError(f"waveforms of different shapes : {sorted({s.shape for s in sigs})}")

    return np.stack(sigs)