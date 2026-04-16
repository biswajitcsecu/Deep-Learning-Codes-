#!/usr/bin/env python
# coding: utf-8

# In[28]:


import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from tensorflow.keras.layers import Input,Conv2D,Activation,BatchNormalization,Add,Multiply,Concatenate
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.utils import plot_model
from tensorflow.keras.models import Model
import datetime
import pandas as pd
import time


# # Data load

# In[29]:


H,W,CH=[128,128,3]
BATCH_SIZE=16
NOISE_LEVELS=[15,25,50] 

train_files=['Vocal/train/images/'+filename for filename in os.listdir('Vocal/train/images/')]
test_files=['Vocal/test/images/'+filename for filename in os.listdir('Vocal/test/images/')]


# In[30]:


def _parse_function(filename):
    image_string = tf.io.read_file(filename)
    image_decoded = tf.image.decode_jpeg(image_string, channels=3)
    image_decoded=tf.image.resize(image_decoded, [H,W], method='nearest')
    image = tf.cast(image_decoded, tf.float32)/255.

    noise_level=np.random.choice(NOISE_LEVELS)
    noisy_image=image+tf.random.normal(shape=(H,W,CH),mean=0,stddev=noise_level/255)
    noisy_image=tf.image.resize(noisy_image, [H,W], method='nearest')
    noisy_image=tf.clip_by_value(noisy_image, clip_value_min=0., clip_value_max=1.)

    return noisy_image,image


# In[31]:


#Creating the Dataset
train_dataset = tf.data.Dataset.from_tensor_slices(np.array(train_files)) 
train_dataset = train_dataset.map(_parse_function)
train_dataset = train_dataset.batch(BATCH_SIZE)

test_dataset = tf.data.Dataset.from_tensor_slices(np.array(test_files))
test_dataset = test_dataset.map(_parse_function)
test_dataset = test_dataset.batch(BATCH_SIZE)



# In[32]:


iterator = iter(train_dataset)
a, b = iterator.get_next()

print('Shape of single batch of x : ',a.shape)
print('Shape of single batch of y : ',b.shape)


# # Display samples

# In[33]:


fig, axs = plt.subplots(1,10,figsize=(20,4))
for i in range(10):
    axs[i].imshow(a[i])
    axs[i].get_xaxis().set_visible(False)
    axs[i].get_yaxis().set_visible(False)
    fig.suptitle('Noisy Images',fontsize=20)
plt.show()

fig, axs = plt.subplots(1,10,figsize=(20,4))
for i in range(10):
    axs[i].imshow(b[i])
    axs[i].get_xaxis().set_visible(False)
    axs[i].get_yaxis().set_visible(False)
    fig.suptitle('Ground Truth Images',fontsize=20)
plt.show()


# # Patches creation

# In[34]:


def get_patches(file_name,patch_size,crop_sizes):
    image = cv2.imread(file_name) 
    image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    height, width , channels= image.shape
    patches = []
    for crop_size in crop_sizes: #We will crop the image to different sizes
        crop_h, crop_w = int(height*crop_size),int(width*crop_size)
        image_scaled = cv2.resize(image, (crop_w,crop_h), interpolation=cv2.INTER_CUBIC)
        for i in range(0, crop_h-patch_size+1, patch_size):
            for j in range(0, crop_w-patch_size+1, patch_size):                
                x = image_scaled[i:i+patch_size, j:j+patch_size]
                patches.append(x)
    return patches

def create_image_from_patches(patches,image_shape):
    image=np.zeros(image_shape) 
    patch_size=patches.shape[1]
    p=0
    for i in range(0,image.shape[0]-patch_size+1,patch_size):
        for j in range(0,image.shape[1]-patch_size+1,patch_size):
            image[i:i+patch_size,j:j+patch_size]=patches[p] 
            p+=1
    return np.array(image)

def predict_fun(model,image_path,noise_level=30):
    patches=get_patches(image_path,128,[1])
    test_image=cv2.imread(image_path)
    patches=np.array(patches)
    ground_truth=create_image_from_patches(patches,test_image.shape)
    
    patches = patches.astype('float32') /255.
    patches_noisy = patches+ tf.random.normal(shape=patches.shape,mean=0,stddev=noise_level/255) 
    patches_noisy = tf.clip_by_value(patches_noisy, clip_value_min=0., clip_value_max=1.)
    noisy_image=create_image_from_patches(patches_noisy,test_image.shape)
    denoised_patches=model.predict(patches_noisy)
    
    denoised_patches=tf.clip_by_value(denoised_patches, clip_value_min=0., clip_value_max=1.)
    
    denoised_image=create_image_from_patches(denoised_patches,test_image.shape)
    
    return patches_noisy,denoised_patches,ground_truth/255.,noisy_image,denoised_image


def plot_patches(patches_noisy,denoised_patches):
    fig, axs = plt.subplots(2,10,figsize=(20,4))
    
    for i in range(10):        
        axs[0,i].imshow(patches_noisy[i])
        axs[0,i].title.set_text(' Noisy')
        axs[0,i].get_xaxis().set_visible(False)
        axs[0,i].get_yaxis().set_visible(False)
        
        axs[1,i].imshow(denoised_patches[i])
        axs[1,i].title.set_text('Denoised')
        axs[1,i].get_xaxis().set_visible(False)
        axs[1,i].get_yaxis().set_visible(False)
    plt.show()

def plot_predictions(ground_truth,noisy_image,denoised_image):
    fig, axs = plt.subplots(1,3,figsize=(15,15))
    axs[0].imshow(ground_truth)
    axs[0].title.set_text('Ground Truth')
    axs[1].imshow(noisy_image)
    axs[1].title.set_text('Noisy Image')
    axs[2].imshow(denoised_image)
    axs[2].title.set_text('Denoised Image')
    plt.show()


def PSNR(gt, image, max_value=1):
    mse = np.mean((gt - image) ** 2)
    if mse == 0:
        return 100
    return 20 * np.log10(max_value / (np.sqrt(mse)))


# # RIDNET Model

# In[35]:


def EAM(input):
    x=Conv2D(64, (3,3), dilation_rate=1,padding='same',activation='relu')(input)
    x=Conv2D(64, (3,3), dilation_rate=2,padding='same',activation='relu')(x)
    
    y=Conv2D(64, (3,3), dilation_rate=3,padding='same',activation='relu')(input)
    y=Conv2D(64, (3,3), dilation_rate=4,padding='same',activation='relu')(y)
    
    z=Concatenate(axis=-1)([x,y])
    z=Conv2D(64, (3,3),padding='same',activation='relu')(z)
    add_1=Add()([z, input])
    
    z=Conv2D(64, (3,3),padding='same',activation='relu')(add_1)
    z=Conv2D(64, (3,3),padding='same')(z)
    add_2=Add()([z,add_1])
    add_2 = Activation('relu')(add_2)
    
    z=Conv2D(64, (3,3),padding='same',activation='relu')(add_2)
    z=Conv2D(64, (3,3),padding='same',activation='relu')(z)
    z=Conv2D(64, (1,1),padding='same')(z)
    add_3=Add()([z,add_2])
    add_3 = Activation('relu')(add_3)
    
    
    z = GlobalAveragePooling2D()(add_3)
    z = tf.expand_dims(z,1)
    z = tf.expand_dims(z,1)
    z=Conv2D(4, (3,3),padding='same',activation='relu')(z)
    z=Conv2D(64, (3,3),padding='same',activation='sigmoid')(z)
    mul=Multiply()([z, add_3])
    
    return mul



# In[36]:


def RIDNET():
    input = Input((H, W, CH),name='input')
    feat_extraction =Conv2D(64, (3,3),padding='same')(input)
    eam_1=EAM(feat_extraction)
    eam_2=EAM(eam_1)
    eam_3=EAM(eam_2)
    eam_4=EAM(eam_3)
    x=Conv2D(3, (3,3),padding='same')(eam_4)
    add_2=Add()([x, input])
    
    model=Model(input,add_2)
    return model



# # Model train

# In[37]:


tf.keras.backend.clear_session()
tf.random.set_seed(6908)
ridnet = RIDNET()


# In[38]:


ridnet.compile(optimizer=tf.keras.optimizers.Adam(1e-03), loss=tf.keras.losses.MeanAbsoluteError())


# In[39]:


ridnet.summary()


# In[40]:


dot_img_file = 'ridnet.png'
tf.keras.utils.plot_model(ridnet, to_file=dot_img_file, show_shapes=True)


# In[41]:


def scheduler(epoch,lr):
    return lr*0.9

checkpoint_path = "ridnet.h5"
checkpoint_dir = os.path.dirname(checkpoint_path)
cp_callback = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_path,
                                                 save_weights_only=False,verbose=0,save_best_only=False)

lrScheduler = tf.keras.callbacks.LearningRateScheduler(scheduler)
callbacks = [cp_callback,lrScheduler]


# In[42]:


nepochs=1
history=ridnet.fit( train_dataset,shuffle=True,epochs=nepochs,
                   validation_data= test_dataset,callbacks=callbacks,
                   max_queue_size=16,workers=1,verbose=1,
                   use_multiprocessing=True
                  )



# In[43]:


print(history.history.keys())


# In[51]:


def plot_history(model_history,keys):
    m,val_m = keys
    plt.plot(model_history.history[m])
    plt.plot(model_history.history[val_m])
    plt.ylabel(m)
    plt.xlabel('epoch')
    plt.legend(['train', 'validation'], loc='upper left')
    plt.show()

plot_history(history,['loss','val_loss'])


# # Evaluation

# In[52]:


path='Vocal/test/images/p1.png'
patches_noisy,denoised_patches,ground_truth,noisy_image,denoised_image=predict_fun(ridnet,path,noise_level=25)
print('PSNR of Noisy Image : ',PSNR(ground_truth,noisy_image))
print('PSNR of Denoised Image : ',PSNR(ground_truth,denoised_image))
plot_patches(patches_noisy,denoised_patches)


# In[55]:


plot_predictions(ground_truth,noisy_image,denoised_image)


# # Residual Learning

# In[47]:


model_res=Model(ridnet.input,ridnet.get_layer('conv2d_49').output)
path='Vocal/test/images/p1.png'
patches_noisy,denoised_patches,ground_truth,noisy_image,residual_image=predict_fun(model_res,path,noise_level=25)


# In[49]:


#Display predicted result 
fig, axs = plt.subplots(1,3,figsize=(15,15))
axs[0].imshow(ground_truth)
axs[0].title.set_text('Ground Truth')
axs[1].imshow(noisy_image)
axs[1].title.set_text('Noisy Image')
axs[2].imshow(residual_image)
axs[2].title.set_text('Residual Image')

plt.show()


# In[ ]:





# In[ ]:




