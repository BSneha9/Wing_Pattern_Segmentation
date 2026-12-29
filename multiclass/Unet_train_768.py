"""
Train Multi-class U-net segmentation model:
- Backbone - resnet
- Multi-class (5-class) model
- Image size = 768
 
Run:   python Unet_train_768.py \
    --dir /home/project/Segmentation_training \
    --dataset_dir /home/project/Segmentation_training/dataset \
    --output_dir /home/project/Segmentation_training/output \
    --pixel_values 0 51 102 153 255 \
    --img_size 768 \
    --model resnet34 \
    --batch_sizes 16 32 64 128 \
    --epochs_list 60 80 100

"""

## Load modules 
import tensorflow as tf
import glob
import cv2
import os
import numpy as np
import argparse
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

# Read options from the command line
parser = argparse.ArgumentParser()
parser.add_argument("--dir", type=str, required=True, help="Main working dir")
parser.add_argument("--dataset_dir", type=str, required=True, help="Path to folder containing datasets")
parser.add_argument("--output_dir", type=str, required=True, help="Path to output folder")

parser.add_argument("--pixel_values", type=int, nargs="+", default=[0, 51, 102, 153, 255], help="List of grayscale values used for the classes in the masks (default: %(default)s)")
parser.add_argument("--img_size", type=int, default=768, help="Image size (default: %(default)s)")
parser.add_argument("--model", type=str, default='resnet34', help="Backbone for the segmentation model (default: %(default)s)")
parser.add_argument("--batch_sizes", type=int, nargs="+", default=[16, 32, 64, 128], help="List of batch sizes to try (default: %(default)s)")
parser.add_argument("--epochs_list", type=int, nargs="+", default=[60, 80, 100], help="List of epoch counts to try (default: %(default)s)")
args = parser.parse_args()



########################################################
## Chnage working dir

os.chdir(args.dir)

########################################################
## Loading dataset

with open(os.path.join(args.dataset_dir, "train_image_augmented.pickle"), "rb") as f:
    train_images = pickle.load(f)
with open(os.path.join(args.dataset_dir, "train_Bmask_augmented.pickle"), "rb") as f:
    train_Bmask = pickle.load(f)
with open(os.path.join(args.dataset_dir, "val_image.pickle"), "rb") as f:
    val_images = pickle.load(f)
with open(os.path.join(args.dataset_dir, "val_Bmask.pickle"), "rb") as f:
    val_Bmask = pickle.load(f)


print("train_images shape: ", train_images.shape)
print("train_Bmask shape: ", train_Bmask.shape)
print("val_images shape: ", val_images.shape)
print("val_Bmask shape: ", val_Bmask.shape)

########################################################
## parameters

patch_size = 256
step = 256
n_classes = 5 # Number of classes for segmentation. 2 = binary.

print("print full image size:  ", args.img_size)
print("print patch size:  ", patch_size)
print("step size:  ", step)
print("Classes:  ", n_classes)


########################################################
## Resizing and patching images:-

x_train =[]
for img in train_images:    
  img = cv2.resize(img, (fargs.img_size, args.img_size))
  patch_img = patchify(img, (patch_size, patch_size, 3), step=step)
  for i in range(patch_img.shape[0]):
      for j in range(patch_img.shape[1]):
          single_patch_img = patch_img[i,j,:,:]
          single_patch_img = np.squeeze(single_patch_img)
          x_train.append(single_patch_img)

x_train = np.array(x_train)
print("img patches shape:  " ,x_train.shape)


y_train = []
for img in train_Mmask: 
  # img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  img = cv2.resize(img, (args.img_size, args.img_size), interpolation=cv2.INTER_NEAREST)   
  unique_values = np.unique(img)
  mapping = {val: args.pixel_values[idx % len(args.pixel_values)] for idx, val in enumerate(unique_values)}
  img = np.vectorize(mapping.get)(img)
  patch_msk = patchify(img, (patch_size, patch_size), step=step)
  for i in range(patch_msk.shape[0]):
      for j in range(patch_msk.shape[1]):
          single_patch_mask = patch_msk[i,j,:,:]
          y_train.append(single_patch_mask)
            
y_train = np.array(y_train)
print("msk multi patches shape:  " , y_train.shape)


x_test =[]
for img in val_images:    
  img = cv2.resize(img, (args.img_size, args.img_size))
  patch_img = patchify(img, (patch_size, patch_size, 3), step=step)
  for i in range(patch_img.shape[0]):
      for j in range(patch_img.shape[1]):
          single_patch_img = patch_img[i,j,:,:]
          single_patch_img = np.squeeze(single_patch_img)
          x_test.append(single_patch_img)

x_test = np.array(x_test)
print("img patches shape:  " ,x_test.shape)


y_test = []
for img in val_Mmask: 
  # img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  img = cv2.resize(img, (args.img_size, args.img_size), interpolation=cv2.INTER_NEAREST)   
  unique_values = np.unique(img)
  mapping = {val: args.pixel_values[idx % len(args.pixel_values)] for idx, val in enumerate(unique_values)}
  img = np.vectorize(mapping.get)(img)
  patch_msk = patchify(img, (patch_size, patch_size), step=step)
  for i in range(patch_msk.shape[0]):
      for j in range(patch_msk.shape[1]):
          single_patch_mask = patch_msk[i,j,:,:]
          y_test.append(single_patch_mask)
            
y_test = np.array(y_test)
print("msk multi patches shape:  " , y_test.shape)


del train_images, train_Mmask, val_images, val_Mmask, img, patch_img, patch_msk, single_patch_mask, single_patch_img
gc.collect()



########################################################
## Encode labels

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


########################################################
## setting tensorflow as the framework

sm.set_framework('tf.keras')
sm.framework() 

y_train = to_categorical(y_train, num_classes=n_classes) # masks fo the training images
y_train = y_train.reshape((y_train.shape[0], y_train.shape[1], y_train.shape[2], n_classes))

y_test = to_categorical(y_test, num_classes=n_classes) # masks fo the testing images
y_test = y_test.reshape((y_test.shape[0], y_test.shape[1], y_test.shape[2], n_classes))

print("x_train shape: ", x_train.shape)
print("y_train shape: ", y_train.shape)
print("x_test shape: ", x_test.shape)
print("y_test shape: ", y_test.shape)

########################################################
## Model and backbone selection


print("model : ", args.model)
preprocess_input = sm.get_preprocessing(args.model)

# preprocess input (all images - test and train)
x_train_new = preprocess_input(x_train)
x_test_new = preprocess_input(x_test)

del x_train, x_test
gc.collect()

########################################################
## Model training

BS = args.batch_sizes
EL = args.epochs_list


for batch_size in BS:
    for epochs in EL:

        # Create a different folder for each combination
        out_folder = f"{args.output_dir}/Run_{args.img_size}_bs{batch_size}_{epochs}e"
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
        modelres_patch = sm.Unet(args.model, encoder_weights='imagenet', classes=n_classes, activation=activation)
        ## compile keras model with defined optimozer, loss and metrics
        modelres_patch.compile(optimizer=optim, loss='binary_crossentropy', metrics=metrics)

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
        modelres_patch.save(f"{out_folder}/res_binary_{epochs}e_{args.img_size}_patch.hdf5")
        modelres_patch.save(f"{out_folder}/res_binary_{epochs}e_{args.img_size_patch.keras")
        modelres_patch.save_weights(f"{out_folder}/res_binary_{epochs}e_{args.img_size}_patch_weights.h5")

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


########################################################
## Print the current date and time
print("All training completed! ")
print("Current date and time:", datetime.now())
