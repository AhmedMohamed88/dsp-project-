import numpy as np
from scipy.signal import butter, filtfilt


def normalize_signal(samples):
    min_val = np.min(samples)
    max_val = np.max(samples)
    normalized_signal = (samples - min_val) / (max_val - min_val)
    return normalized_signal


def remove_dc(samples):
    dc_component = np.mean(samples)
    signal_no_dc = [sample - dc_component for sample in samples]
    return signal_no_dc


def butter_Banpass_filter(data, Low_Cutoff=1, High_Cutoff=40, SamplingRate=360, order=2):
    nyq = 0.5 * SamplingRate
    low = Low_Cutoff / nyq
    high = High_Cutoff / nyq
    b, a = butter(order, [low, high], btype='band', analog=False, fs=None)
    filtered_data = filtfilt(b, a, data)
    return filtered_data


"""def pre_processing(data):
    mean_removal = data.apply(remove_dc, axis=1)
    filtered_signal = mean_removal.apply(butter_Banpass_filter, axis=1)
    normalized_data = filtered_signal.apply(normalize_signal, axis=1)

    return normalized_data"""


def pre_processing(data):
    data = data.transpose()
    mean_removal = data.apply(remove_dc)
    filtered_signal = mean_removal.apply(butter_Banpass_filter)
    normalized_data = filtered_signal.apply(normalize_signal)

    return normalized_data.transpose()
