import numpy as np
import pandas as pd

#Load both files
trial_points = pd.read_csv("/home/javeth/Documents/Advance_python/mini_project_2_data/events_file_ordered.csv")
#trial_points = trial_points.astype(int)
#print(trial_points.head())

ecog_data = pd.read_csv("/home/javeth/Documents/Advance_python/mini_project_2_data/brain_data_channel_one.csv", header=None)
ecog_data = ecog_data.iloc[:, 0].astype(float).to_numpy()

#print(ecog_data.shape)
#print(ecog_data[:10])

#sanitity check: max starting index must be smaller than the length of ecog_data
#print("Max index in trial_points:", trial_points["starting_point"].max())

#print("Length of ecog_data:", len(ecog_data))


def calc_mean_erp(trial_points, ecog_data):
    trial_points = trial_points.astype(int)

    #Define the ERP window in ms
    pre =200
    post = 1000
    win_len = pre + post +1 #1201

    print( "window length:", win_len)

    #checking edge safety

    starts = trial_points["starting_point"].to_numpy()
    valid_mask = (starts - pre >= 0) & (starts + post < len(ecog_data))

    print("total events:", len(starts))
    print("valid events:", valid_mask.sum())
    print("invalid events (edge cases):", (~valid_mask).sum())
    
    fingers_erp_mean = np.full((5, win_len), np.nan) #final size 5 x 1201

    for f in range(1, 6):
        finger_mask = (trial_points["finger"].to_numpy() == f)
        finger_valid = finger_mask & valid_mask
        finger_starts = starts[finger_valid]

        epochs = []

        for s in finger_starts:
            epoch =  ecog_data[s - pre : s + post + 1]
            epochs.append(epoch)

        if len(epochs) == 0:
            continue
        
        epochs = np.stack(epochs, axis=0)
        mean_erp = epochs.mean(axis=0)

        fingers_erp_mean[f -1, :] = mean_erp

    print(fingers_erp_mean.shape)

    #plotting the ERPs:

    import matplotlib.pyplot as plt

    time = np.arange(-pre, post +1) #create time vector in ms

    plt.figure()

    for f in range(5):
        plt.plot(time, fingers_erp_mean[f, :], label=f"finger {f+1}")


    plt.axvline(0, linestyle="--")  # movement onset
    plt.xlabel("Time (ms)")
    plt.ylabel("Mean ECoG amplitude")
    plt.title("Mean ERP per Finger")
    plt.legend()
    plt.savefig("mean_erp_per_finger.png", dpi=300)
    plt.show()

    return fingers_erp_mean

fingers_erp_mean = calc_mean_erp(trial_points, ecog_data)