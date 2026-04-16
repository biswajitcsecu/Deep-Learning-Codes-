#!/usr/bin/env python
# coding: utf-8

# In[15]:


import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import glob
import os
import cv2
import random
from numpy import asarray
from itertools import repeat
import imageio
from imageio import imread
from PIL import Image
from skimage.transform import resize as imresize
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

from keras import Input
from keras.applications import VGG19
from keras.callbacks import TensorBoard
from keras.layers import BatchNormalization, Activation, LeakyReLU, Add, Dense
from keras.layers import Conv2D, UpSampling2D
from keras.models import Model
from keras.optimizers import Adam
from matplotlib.pyplot import subplots, savefig, title, xticks, yticks, show
from tensorflow.keras.preprocessing.image import array_to_img
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Conv2D, Dense, Add, Rescaling
import pytorch_lightning as pl
from tensorflow.keras.layers import BatchNormalization, GlobalAvgPool2D, LeakyReLU, Lambda
from tensorflow.keras.losses import MeanSquaredError, BinaryCrossentropy
from tensorflow import reduce_mean
from tensorflow.keras.losses import Reduction
from tensorflow.keras.applications import VGG19


import warnings
warnings.filterwarnings("ignore")


# In[16]:


# data path
TRAIN_PATH = 'Brighten/train/'
VAL_PATH = 'Brighten/val/'
TEST_PATH = 'Brighten/test/'

low_shape = (128, 128, 3)
high_shape = (128, 128, 3)


# In[17]:


def load(path,shape):
    img= cv2.imread(path)
    img= cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img= cv2.resize(img, shape)
    return img


# In[18]:


def get_data(directory):
    X = []
    y = []
    for folder in glob.glob(directory+ str('/*')):
        for img_path in glob.glob(folder+ str('/*')):      
            if folder == os.path.join(directory, 'low'):
                X.append(load(img_path, low_shape[:-1]))
            elif folder == os.path.join(directory, 'high'):
                y.append(load(img_path, high_shape[:-1]))

    X = np.array(X)
    y = np.array(y)
    return X, y


# In[19]:


LR_train, HR_train = get_data('Brighten/train')
LR_train.shape, HR_train.shape


# In[20]:


LR_train, LR_val, HR_train, HR_val = train_test_split(LR_train, HR_train, test_size=0.1)
print(LR_train.shape, HR_train.shape)
print(LR_val.shape, HR_val.shape)


# In[21]:


lowres, highres = LR_train[:9], HR_train[:9]

# Hight Resolution Images
plt.figure(figsize=(10, 10))
for i in range(9):
    ax = plt.subplot(3, 3, i + 1)
    plt.imshow(highres[i])
    plt.title(highres[i].shape)
    plt.axis("off")

# Low Resolution Images
plt.figure(figsize=(10, 10))
for i in range(9):
    ax = plt.subplot(3, 3, i + 1)
    plt.imshow(lowres[i])
    plt.title(lowres[i].shape)
    plt.axis("off")    
    
def PSNR(super_resolution, high_resolution):
    # Max value of pixel is 255
    psnr_value = tf.image.psnr(high_resolution, super_resolution, max_val=255)[0]
    return psnr_value


# In[23]:


class ESRGAN(object):
    def generator(scaling_factor, feature_maps, residual_blocks, leaky_alpha,residual_scalar):
        input_layer = Input((None, None, 3))
        xIn = Rescaling(scale=1.0/255, offset=0.0)(input_layer)

        xIn = Conv2D(filters=feature_maps, kernel_size=9, padding="same")(xIn)
        xIn = LeakyReLU(leaky_alpha)(xIn)

        # construct the residual in residual block
        x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(xIn)
        x1 = LeakyReLU(leaky_alpha)(x)
        x1 = Add()([xIn, x1])

        x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(x1)
        x2 = LeakyReLU(leaky_alpha)(x)
        x2 = Add()([x1, x2])

        x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(x2)
        x3 = LeakyReLU(leaky_alpha)(x)
        x3 = Add()([x2, x3])

        x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(x3)
        x4 = LeakyReLU(leaky_alpha)(x)
        x4 = Add()([x3, x4])
        x4 = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(x4)

        xSkip = Add()([xIn, x4])

        # scale the residual outputs with a scalar between [0,1]
        xSkip = Lambda(lambda x: x * residual_scalar)(xSkip)

        # create a number of residual in residual blocks
        for blockId in range(residual_blocks-1):
            x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(xSkip)
            x1 = LeakyReLU(leaky_alpha)(x)
            x1 = Add()([xSkip, x1])

            x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(x1)
            x2 = LeakyReLU(leaky_alpha)(x)
            x2 = Add()([x1, x2])

            x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(x2)
            x3 = LeakyReLU(leaky_alpha)(x)
            x3 = Add()([x2, x3])

            x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(x3)
            x4 = LeakyReLU(leaky_alpha)(x)
            x4 = Add()([x3, x4])
            x4 = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(x4)

            xSkip = Add()([xSkip, x4])
            xSkip = Lambda(lambda x: x * residual_scalar)(xSkip)

        x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(xSkip)
        x = Add()([xIn, x])

        x = Conv2D(filters=3, kernel_size=9, padding="same", activation="tanh")(x)
        output_layer = Rescaling(scale=127.5, offset=127.5)(x)

        generator = Model(inputs=input_layer, outputs=output_layer)

        return generator

    def discriminator(feature_maps, leaky_alpha, disc_blocks):
        input_layer = Input((None, None, 3))

        x = Rescaling(scale=1.0/127.5, offset=-1)(input_layer)
        x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(x)
        x = LeakyReLU(leaky_alpha)(x)

        x = Conv2D(filters=feature_maps, kernel_size=3, padding="same")(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(leaky_alpha)(x)

    # create a downsample conv kernel config
        downConvConf = {"strides": (2,2),"padding": "same",}

        # create a number of discriminator blocks
        for i in range(1, disc_blocks):

            x = Conv2D(filters=feature_maps * (2 ** i), kernel_size=3, **downConvConf)(x)
            x = BatchNormalization()(x)
            x = LeakyReLU(leaky_alpha)(x)

            x = Conv2D(filters=feature_maps * (2 ** i), kernel_size=3, padding="same")(x)
            x = BatchNormalization()(x)
            x = LeakyReLU(leaky_alpha)(x)

        x = GlobalAvgPool2D()(x)
        x = LeakyReLU(leaky_alpha)(x)
        output_layer = Dense(1, activation="sigmoid")(x)

        discriminator = Model(inputs=input_layer, outputs=output_layer)

        return discriminator


# In[24]:


class Losses:
    def __init__(self):
        pass
    
    def bce_loss(self, real, pred):
        bce = BinaryCrossentropy(reduction=Reduction.NONE)
        loss = bce(real, pred)
        loss = reduce_mean(loss)
        return loss
    
    def mse_loss(self, real, pred):
        mse = MeanSquaredError(reduction=Reduction.NONE)
        loss = mse(real, pred)
        loss = reduce_mean(loss)
        return loss


# In[25]:


class ESRGANTraining(Model):
    
    def __init__(self, generator, discriminator, vgg, batch_size):
        super().__init__()
        self.generator = generator
        self.discriminator = discriminator
        self.vgg = vgg
        self.batch_size = batch_size
    def compile(self, generator_optimizer, discriminator_optimizer, bce_loss, mse_loss):
        super().compile()
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer

        self.bce_loss = bce_loss
        self.mse_loss = mse_loss
    
    def train_step(self, images):
        (lr_images, hr_images) = images
        lr_images = tf.cast(lr_images, tf.float32)
        hr_images = tf.cast(hr_images, tf.float32)

        sr_images = self.generator(lr_images)
        combined_images = concat([sr_images, hr_images], axis=0)
        labels = concat([zeros((self.batch_size, 1)), ones((self.batch_size, 1))], axis=0)
        
        with GradientTape() as tape:
            raw_preds = self.discriminator(combined_images)
            raw_fake = raw_preds[:self.batch_size]
            raw_real = raw_preds[self.batch_size:]

            predFake = sigmoid(raw_fake - reduce_mean(raw_real)) 
            predReal = sigmoid(raw_real - reduce_mean(raw_fake))

            predictions = concat([predFake, predReal], axis=0)
            d_loss = self.bce_loss(labels, predictions)

        grads = tape.gradient(d_loss, self.discriminator.trainable_variables)
        
        self.discriminator_optimizer.apply_gradients(zip(grads, 
                                                         self.discriminator.trainable_variables))
        miss_leading_labels = ones((self.batch_size, 1))

        with GradientTape() as tape:
            fake_images = self.generator(lr_images)

            raw_preds = self.discriminator(fake_images)
            real_preds = self.discriminator(hr_images)
            relativistic_preds = raw_preds - reduce_mean(real_preds)
            predictions = sigmoid(relativistic_preds)

            g_loss = self.bce_loss(miss_leading_labels, predictions)

            pixel_loss = self.mse_loss(hr_images, fake_images)

            sr_VGG = tf.keras.applications.vgg19.preprocess_input(fake_images)
            sr_VGG = self.vgg(sr_VGG) / 12.75
            hr_VGG = tf.keras.applications.vgg19.preprocess_input(hr_images)
            hr_VGG = self.vgg(hr_VGG) / 12.75

            perc_loss = self.mse_loss(hr_VGG, sr_VGG)

            g_total_loss = 5e-3 * g_loss + perc_loss + 1e-2 * pixel_loss
        grads = tape.gradient(g_total_loss, self.generator.trainable_variables)
        self.generator_optimizer.apply_gradients(zip(grads, self.generator.trainable_variables))
        
        return {"d_loss": d_loss, "g_total_loss": g_total_loss, "g_loss": g_loss,"perc_loss": perc_loss, 
                "pixel_loss": pixel_loss}


# In[26]:


class VGG:
    def build():
        vgg = VGG19(input_shape=(None, None, 3), weights="imagenet", include_top=False)
        model = Model(vgg.input, vgg.layers[20].output)
        return model


# In[27]:


BASE_IMAGE_PATH = "Samples_save"
os.makedirs(BASE_IMAGE_PATH, exist_ok=True)

# dataset specs
SCALING_FACTOR = 1

# GAN model specs
FEATURE_MAPS = 64
RESIDUAL_BLOCKS = 16
LEAKY_ALPHA = 0.2
DISC_BLOCKS = 4
RESIDUAL_SCALAR = 0.2

# training specs
PRETRAIN_LR = 1e-4
FINETUNE_LR = 3e-5

PRETRAIN_EPOCHS = 5
FINETUNE_EPOCHS = 1

INFER_BATCH_SIZE = 2
TRAIN_BATCH_SIZE = 8


# In[28]:


os.makedirs("model", exist_ok=True)
gen_model_path = "model/gen_model.h5"
ESRGAN_model_path = "model/ESRGAN_model.h5"


# In[ ]:


losses = Losses()
generator = ESRGAN.generator(scaling_factor=SCALING_FACTOR,feature_maps=FEATURE_MAPS,
                             residual_blocks=RESIDUAL_BLOCKS,leaky_alpha=LEAKY_ALPHA,residual_scalar=RESIDUAL_SCALAR)

generator.compile(optimizer=Adam(learning_rate=PRETRAIN_LR),loss=losses.mse_loss)

print("[INFO:] pretraining ESRGAN generator ...")
generator.fit(LR_train, HR_train, epochs=PRETRAIN_EPOCHS, batch_size=TRAIN_BATCH_SIZE)


# In[ ]:


print("[INFO:] saving the pretrained generator...")
generator.save(gen_model_path)


# In[ ]:


esrgan_pre_gen_pred = generator.predict(np.array([LR_val[0]]))
plt.imshow(array_to_img(esrgan_pre_gen_pred.reshape(high_shape)*255))


# In[ ]:


losses = Losses()
generator = load_model(gen_model_path,custom_objects={"mse_loss": losses.mse_loss})

vgg = VGG.build()
discriminator = ESRGAN.discriminator(feature_maps=FEATURE_MAPS,leaky_alpha=LEAKY_ALPHA,disc_blocks=DISC_BLOCKS)

esrgan = ESRGANTraining(generator=generator, discriminator=discriminator,vgg=vgg, batch_size=TRAIN_BATCH_SIZE)

esrgan.compile(discriminator_optimizer=Adam(learning_rate=FINETUNE_LR),generator_optimizer=Adam(learning_rate=FINETUNE_LR),
               bce_loss=losses.bce_loss,mse_loss=losses.mse_loss)

print("[INFO:] training ESRGAN...")
esrgan.fit(LR_train, HR_train, epochs=FINETUNE_EPOCHS, batch_size=TRAIN_BATCH_SIZE)

print("[INF1:] saving ESRGAN generator to {}...".format(ESRGAN_model_path))
esrgan.generator.save(ESRGAN_model_path)


# In[ ]:


lr_image, hr_image = LR_val, HR_val

print("[INF2:] loading the pre-trained and fully trained ESRGAN model...")
esrgan_pre_gen = load_model(gen_model_path, compile=False)
esrgan_gen = load_model(ESRGAN_model_path, compile=False)

print("[INF3:] making predictions with pre-trained and fully trained ESRGAN model...")
esrgan_pre_gen_pred = esrgan_pre_gen.predict(lr_image)
esrgan_gen_pred = esrgan_gen.predict(hr_image)


# In[ ]:


def zoom_into_images(image, imageTitle):
    (fig, ax) = subplots()
    im = ax.imshow(array_to_img(image[::-1]), origin="lower")
    title(imageTitle)

    axins = zoomed_inset_axes(ax, 2, loc=2)
    axins.imshow(array_to_img(image[::-1]), origin="lower")

    (x1, x2, y1, y2) = 20, 40, 20, 40

    axins.set_xlim(x1, x2)

    axins.set_ylim(y1, y2)

    yticks(visible=False)
    xticks(visible=False)

    mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="blue")

    imagePath = os.path.join(BASE_IMAGE_PATH, f"{imageTitle}.png")
    savefig(imagePath)

    show()


# In[ ]:


GRID_IMAGE_PATH = os.path.join(BASE_IMAGE_PATH, "grid.png")

print("[INF4:] plotting the ESRGAN predictions...")
(fig, axes) = subplots(nrows=INFER_BATCH_SIZE, ncols=4,figsize=(50, 50))

for (ax, lowRes, esrPreIm, esrGanIm, highRes) in zip(axes,lr_image, esrgan_pre_gen_pred,esrgan_gen_pred, hr_image):
    ax[0].imshow(array_to_img(lowRes))
    ax[0].set_title("Low Resolution Image")

    ax[1].imshow(array_to_img(esrPreIm))
    ax[1].set_title("ESRGAN Pretrained")

    ax[2].imshow(array_to_img(esrGanIm))
    ax[2].set_title("ESRGAN")

    ax[3].imshow(array_to_img(highRes))
    ax[3].set_title("High Resolution Image")

if not os.path.exists(BASE_IMAGE_PATH):
    os.makedirs(BASE_IMAGE_PATH)

print("[INF5:] saving the ESRGAN predictions to disk...")
fig.savefig(GRID_IMAGE_PATH)

zoom_into_images(esrgan_pre_gen_pred[0], "ESRGAN Pretrained")
zoom_into_images(esrgan_gen_pred[0], "ESRGAN")





