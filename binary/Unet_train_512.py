parser.add_argument("dir", help="Main working dir")
parser.add_argument("", type=int, default=, help="")
parser.add_argument("", type=int, default=, help="")
parser.add_argument("dataset_dir", help="Path to folder containing datasets")

parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64, 128],
                    help="Batch sizes to try (default: %(default)s)")
parser.add_argument("--epochs-list", type=int, nargs="+", default=[60, 80, 100],
                    help="Epoch counts to try (default: %(default)s)")



## Load modules 
import tensorflow as tf
import glob
import cv2
import os
import numpy as np
from matplotlib import pyplot as plt
import keras 
import pickle
import random
import matplotlib.pyplot as plt
from skimage import img_as_ubyte
from keras.metrics import MeanIoU
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from patchify import patchify
from datetime import datetime
import gc
import segmentation_models as sm

print(tf.__version__)
print(keras.__version__)


print("Current date and time:", datetime.now())
print("\n")


########################################################
# working directory
main_dir = args.dir
os.chdir(main_dir)

########################################################
# Loading dataset
dataset_path = args.dataset_dir

with open(os.path.join(dataset_path, "train_image_augmented.pickle"), "rb") as f:
    train_images = pickle.load(f)

with open(os.path.join(dataset_path, "train_Bmask_augmented.pickle"), "rb") as f:
    train_Bmask = pickle.load(f)

pickle_in = open("/home/sbhansal_ext/Zyg_manlia/dataset/val_image.pickle","rb")
val_images = pickle.load(pickle_in)
pickle_in = open("/home/sbhansal_ext/Zyg_manlia/dataset/val_Bmask.pickle","rb")
val_Bmask = pickle.load(pickle_in)



print("train_images shape: ", train_images.shape)
print("train_Bmask shape: ", train_Bmask.shape)
print("val_images shape: ", val_images.shape)
print("val_Bmask shape: ", val_Bmask.shape)

########################################################

full_SIZE = 512
patch_size = 256
step = 256
n_classes=2 #Number of classes for segmentation

print("print full image size:  ", full_SIZE)
print("print patch size:  ", patch_size)
print("step size:  ", step)
print("Classes:  ", n_classes)


########################################################

#Resizing and patching images:-
x_train =[]

for img in train_images:    
  img = cv2.resize(img, (full_SIZE, full_SIZE))
  patch_img = patchify(img, (patch_size, patch_size, 3), step=step)
  for i in range(patch_img.shape[0]):
      for j in range(patch_img.shape[1]):
          single_patch_img = patch_img[i,j,:,:]
          single_patch_img = np.squeeze(single_patch_img)
          x_train.append(single_patch_img)

x_train = np.array(x_train)
print("img patches shape:  " ,x_train.shape)


y_train = []
unique_pixels = [0, 255]

for img in train_Bmask: 
  # img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  img = cv2.resize(img, (full_SIZE, full_SIZE), interpolation=cv2.INTER_NEAREST)   
  unique_values = np.unique(img)
  mapping = {val: unique_pixels[idx % len(unique_pixels)] for idx, val in enumerate(unique_values)}
  img = np.vectorize(mapping.get)(img)
  patch_msk = patchify(img, (patch_size, patch_size), step=step)
  for i in range(patch_msk.shape[0]):
      for j in range(patch_msk.shape[1]):
          single_patch_mask = patch_msk[i,j,:,:]
          y_train.append(single_patch_mask)
            
y_train = np.array(y_train)
print("msk binary patches shape:  " , y_train.shape)


x_test =[]

for img in val_images:    
  img = cv2.resize(img, (full_SIZE, full_SIZE))
  patch_img = patchify(img, (patch_size, patch_size, 3), step=step)
  for i in range(patch_img.shape[0]):
      for j in range(patch_img.shape[1]):
          single_patch_img = patch_img[i,j,:,:]
          single_patch_img = np.squeeze(single_patch_img)
          x_test.append(single_patch_img)

x_test = np.array(x_test)
print("img patches shape:  " ,x_test.shape)


y_test = []
unique_pixels = [0, 255]

for img in val_Bmask: 
  # img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  img = cv2.resize(img, (full_SIZE, full_SIZE), interpolation=cv2.INTER_NEAREST)   
  unique_values = np.unique(img)
  mapping = {val: unique_pixels[idx % len(unique_pixels)] for idx, val in enumerate(unique_values)}
  img = np.vectorize(mapping.get)(img)
  patch_msk = patchify(img, (patch_size, patch_size), step=step)
  for i in range(patch_msk.shape[0]):
      for j in range(patch_msk.shape[1]):
          single_patch_mask = patch_msk[i,j,:,:]
          y_test.append(single_patch_mask)
            
y_test = np.array(y_test)
print("msk binary patches shape:  " , y_test.shape)


del train_images, train_Bmask, val_images, val_Bmask, img, patch_img, patch_msk, single_patch_mask, single_patch_img
gc.collect()



####################################################################################
## keeping only the hindwing in the mask

# print("\n keeping only the 2 classes - ENTIRE specimen, background \n")

# # for m in msk_patches:
# #     m[m == 102] = 255  ## bottom wing spot
# #     m[m == 51] = 255  ## top wing spot
# #     m[m == 153] = 255  ## top wing background

# # Convert the appended array to a NumPy array
# msk_patches = np.array(msk_patches)
# # Print the shape of the appended array
# print(msk_patches.shape)


####################################################################################


###############################################
#Encode labels... but binary dim array so need to flatten, encode and reshape
from sklearn.preprocessing import LabelEncoder
labelencoder = LabelEncoder()

n, h, w = y_train.shape
y_train = y_train.reshape(-1,1)
y_train = labelencoder.fit_transform(y_train)
y_train = y_train.reshape(n, h, w)
y_train = np.expand_dims(y_train, axis=3)

n, h, w = y_test.shape
y_test = y_test.reshape(-1,1)
y_test = labelencoder.fit_transform(y_test)
y_test = y_test.reshape(n, h, w)
y_test = np.expand_dims(y_test, axis=3)




####################################################################################

## setting tensorflow as the framework
sm.set_framework('tf.keras')
sm.framework() 


y_train = to_categorical(y_train, num_classes=n_classes) # masks fo the training images. conversting it to cat data
y_train = y_train.reshape((y_train.shape[0], y_train.shape[1], y_train.shape[2], n_classes))


y_test = to_categorical(y_test, num_classes=n_classes) # masks fo the testing images. conversting it to cat data
y_test = y_test.reshape((y_test.shape[0], y_test.shape[1], y_test.shape[2], n_classes))


print("x_train shape: ", x_train.shape)
print("y_train shape: ", y_train.shape)
print("x_test shape: ", x_test.shape)
print("y_test shape: ", y_test.shape)


###########################################################################


### Model and backbone selection
BACKBONEres = 'resnet34'
print("model : ", BACKBONEres)
preprocess_input = sm.get_preprocessing(BACKBONEres)

# preprocess input (all images - test and train)
x_train_new = preprocess_input(x_train)
x_test_new = preprocess_input(x_test)

del x_train, x_test
gc.collect()


####################################################################################

batch_sizes = [16, 32, 64, 128]
epochs_list = [60, 80, 100]


for batch_size in batch_sizes:
    for epochs in epochs_list:

        # Create a different folder for each combination
        out_folder = f"/home/sbhansal_ext/Zyg_manlia/Seg_binary/Run_512_bs{batch_size}_{epochs}e"
        os.makedirs(f"{out_folder}", exist_ok=True)

        ################################################################################
        # Callbacks

        ## model checkpoint
        save_callback = keras.callbacks.ModelCheckpoint(
            f"{out_folder}/checkpoint/",            
            save_weights_only=True, 
            monitor="accuracy", 
            save_best_only=False,     # if True -> will save only the best one
        )


        ## LearningRateScheduler
        ### make another call back that changes the `lr` as the epoch progresses
        def scheduler(epoch, lr):
            if epoch <2:
                return lr            # keeps lr the same for first two 
            else: 
                return lr * 0.99     # decreases by 1% every epoch
        lr_scheduler = keras.callbacks.LearningRateScheduler(scheduler, verbose=1)


        ### saves model history training in form of a datasheet file log.csv.
        filename=f"{out_folder}/log.csv"
        history_logger=tf.keras.callbacks.CSVLogger(filename, 
                                                    separator=",", 
                                                    append=True)


        ################################################################################
        # Other parameters
        activation='sigmoid'
        LR = 0.0001
        optim = tf.optimizers.Adam(LR)
        metrics = [sm.metrics.IOUScore(threshold=0.5), sm.metrics.FScore(threshold=0.5)]

        ################################################################################
        # Create a NEW model for every run

        ## define model
        modelres_patch = sm.Unet(BACKBONEres, encoder_weights='imagenet', classes=n_classes, activation=activation)

        ## compile keras model with defined optimozer, loss and metrics
        ## model1.compile(optim, total_loss, metrics=metrics)
        modelres_patch.compile(optimizer=optim, loss='binary_crossentropy', metrics=metrics)

        # print(modelres_patch.summary())

        ################################################################################
        # Training

        print(f"Batch size = {batch_size}")
        print(f"Epochs = {epochs}")
        print("Starting training...")
        print("Current date and time:", datetime.now())

        history_res=modelres_patch.fit(x_train_new, 
                y_train,
                batch_size=batch_size, 
                epochs=epochs,
                verbose=2,
                validation_data=(x_test_new, y_test),
                # callbacks=[save_callback,lr_scheduler,history_logger]                  
                )

        ####################################################################################
        # Save model, weights, and history
        modelres_patch.save(f"{out_folder}/res_binary_{epochs}e_{full_SIZE}_patch.hdf5")
        modelres_patch.save(f"{out_folder}/res_binary_{epochs}e_{full_SIZE}_patch.keras")
        modelres_patch.save_weights(f"{out_folder}/res_binary_{epochs}e_{full_SIZE}_patch_weights.h5")

        with open(f"{out_folder}/history_res.pkl", "wb") as file_pi:
            pickle.dump(history_res.history, file_pi)

        ####################################################################################


        #plot the training and validation accuracy and loss at each epoch
        loss = history_res.history['loss']
        val_loss = history_res.history['val_loss']
        epochs = range(1, len(loss) + 1)
        plt.clf() ## clears the previous plot
        plt.plot(epochs, loss, 'y', label='Training loss')
        plt.plot(epochs, val_loss, 'r', label='Validation loss')
        plt.title('Training and validation loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig(f"{out_folder}/res_backbone_loss.png")
        plt.show()


        ### IOU THING: COMPAIR THE GROUND TROUTH IMAGE TO THE IMAGE THAT THE MODEL GENERATED. HOW MUCH IS OVERLAPPING
        acc = history_res.history['iou_score']
        val_acc = history_res.history['val_iou_score']
        plt.clf() ## clears the previous plot
        plt.plot(epochs, acc, 'y', label='Training IOU')
        plt.plot(epochs, val_acc, 'r', label='Validation IOU')
        plt.title('Training and validation IOU')
        plt.xlabel('Epochs')
        plt.ylabel('IOU')
        plt.legend()
        plt.savefig(f"{out_folder}/res_backbone_IOU.png")
        plt.show()


        ####################################################################################
        # Print the current date and time
        print("Training completed.")
        print("Current date and time:", datetime.now())


####################################################################################

# Print the current date and time
print("All training completed! ")
print("Current date and time:", datetime.now())
