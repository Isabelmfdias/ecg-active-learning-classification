import numpy as np
import pandas as pd
import os
import scipy.io as sio
from keras.models import Sequential
from keras.layers import BatchNormalization, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Activation
from keras.callbacks import ModelCheckpoint
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from keras.optimizers import Adam
from os import listdir  
from os.path import isfile, join  
import sys
from keras import regularizers
import tensorflow.keras.backend as K
import tensorflow as tf

K.set_image_data_format('channels_last')  # or 'channels_first' if necessary

# Defines the number of classes for classification
number_of_classes = 4

# # Helper function to convert the class probabilities to class labels
def change(x): 
    answer = np.zeros((np.shape(x)[0]))
    for i in range(np.shape(x)[0]):
        max_value = max(x[i, :])
        max_index = list(x[i, :]).index(max_value)
        answer[i] = max_index
    return answer.astype(int)

# Focal Loss function with alpha and gamma parameters to handle class imbalance
def focal_loss_fixed(y_true, y_pred, alpha=0.25, gamma=2.0):
    epsilon = K.epsilon()  
    y_true = K.clip(y_true, epsilon, 1.0 - epsilon)  # Clip true values to avoid out-of-bound values
    y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)  # Clip predicted values to avoid out-of-bound values

    # Cross-entropy loss calculation
    cross_entropy = -y_true * K.log(y_pred)
    
    # Focal loss computation
    loss = alpha * K.pow(1 - y_pred, gamma) * cross_entropy
    
    # Return the sum of losses across all classes
    return K.sum(loss, axis=-1)

# Function to define and train the model
def train_model(X_train, Y_train, X_val, Y_val, batch_size, image_size, number_of_classes):
    model = Sequential()
    
    # First convolutional layer
    model.add(Conv2D(64, (3, 3), activation=None, input_shape=image_size, padding='same'))
    model.add(BatchNormalization())  # Batch normalization to improve convergence
    model.add(Activation('relu'))    # ReLU activation function
    
    # Second convolutional layer
    model.add(Conv2D(64, (3, 3), activation=None, padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    # Deeper convolutional layers with L2 regularization to avoid overfitting
    model.add(Conv2D(128, (3, 3), activation=None, padding='same', kernel_regularizer=regularizers.l2(0.01)))
    model.add(BatchNormalization())
    model.add(Activation('relu'))

    model.add(Conv2D(128, (3, 3), activation=None, padding='same', kernel_regularizer=regularizers.l2(0.01)))
    model.add(BatchNormalization())
    model.add(Activation('relu'))

    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    # More convolutional layers with increasing filters
    model.add(Conv2D(256, (3, 3), activation=None, padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))

    model.add(Conv2D(256, (3, 3), activation=None, padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))

    model.add(Conv2D(256, (3, 3), activation=None, padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))

    model.add(Conv2D(256, (3, 3), activation=None, padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))

    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    model.add(Flatten())

    # Dense layers with dropout for regularization
    model.add(Dense(4096))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.5))

    model.add(Dense(4096))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.5))

    model.add(Dense(1000, activation='relu'))
    model.add(Dense(number_of_classes, activation='softmax'))

    model.compile(optimizer='adam', loss=focal_loss_fixed, metrics=['accuracy'])
    

    checkpointer = ModelCheckpoint(filepath="model_checkpoint.keras", monitor='val_accuracy', save_best_only=True, verbose=1)
    history = model.fit(X_train, Y_train, epochs=50, batch_size=batch_size, validation_data=(X_val, Y_val), callbacks=[checkpointer], class_weight=class_weights, verbose=2)
    
    return history, model


# Function to calculate uncertainty based on the entropy of predictions
def calculate_uncertainty(predictions):
    entropy = -np.sum(predictions * np.log(predictions + 1e-10), axis=1)
    return entropy

# Function for the active learning cycle
def active_learning_cycle(X_labeled, Y_labeled, X_unlabeled, Y_unlabeled, X_val, Y_val, batch_size, image_size, number_of_classes, iterations, acquisition_size):
    allhistories = []  # List to store the history of all iterations
    for i in range(iterations):
        print(f"Iteration {i+1}/{iterations}")
        
        # Train the model on labeled data
        history, finalmodel = train_model(X_labeled, Y_labeled, X_val, Y_val, batch_size, image_size, number_of_classes)
        allhistories.append(history)  # Store the training history of the current iteration
        
        # Predict on the unlabeled data and calculate uncertainty
        predictions = finalmodel.predict(X_unlabeled)
        uncertainty = calculate_uncertainty(predictions)
        
        # Select the most uncertain samples for labeling
        selected_indices = np.argsort(uncertainty)[-acquisition_size:]
        X_labeled = np.concatenate([X_labeled, X_unlabeled[selected_indices]])  # Add selected samples to labeled set
        Y_labeled = np.concatenate([Y_labeled, Y_unlabeled[selected_indices]])
        
        # Remove selected samples from unlabeled set
        X_unlabeled = np.delete(X_unlabeled, selected_indices, axis=0)
        Y_unlabeled = np.delete(Y_unlabeled, selected_indices, axis=0)
        
        # Evaluate the model on the validation set
        predictions_val = finalmodel.predict(X_val)
        score = accuracy_score(change(Y_val), change(predictions_val))
        print(f"Accuracy after iteration {i+1}: {score}")
        
    return finalmodel, allhistories


# Load and preprocess the dataset
mypath = '/content/drive/MyDrive/IA/DeepECG-master/training2017 (1)/'
onlyfiles = [f for f in listdir(mypath) if (isfile(join(mypath, f)) and f[0] == 'A')]
bats = [f for f in onlyfiles if f[7] == 'm']
mats = [f for f in bats if (np.shape(sio.loadmat(os.path.join(mypath, f))['val'])[1] >= 9000)]
check = np.shape(sio.loadmat(mypath + mats[0])['val'])[1]
X = np.zeros((len(mats), check))
for i in range(len(mats)):
    X[i, :] = sio.loadmat(mypath + mats[i])['val'][0,:9000]

# Prepare the target labels for training
target_train = np.zeros((len(mats), 1))
Train_data = pd.read_csv(mypath + 'REFERENCE.csv', sep=',', header=None, names=None)
for i in range(len(mats)):
    if Train_data.loc[Train_data[0] == mats[i][:6], 1].values == 'N':
        target_train[i] = 0
    elif Train_data.loc[Train_data[0] == mats[i][:6], 1].values == 'A':
        target_train[i] = 1
    elif Train_data.loc[Train_data[0] == mats[i][:6], 1].values == 'O':
        target_train[i] = 2
    else:
        target_train[i] = 3

Label_set = np.zeros((len(mats), number_of_classes))
for i in range(np.shape(target_train)[0]):
    dummy = np.zeros((number_of_classes))
    dummy[int(target_train[i])] = 1
    Label_set[i, :] = dummy

# Normalize the input data
scaler = MinMaxScaler(feature_range=(0, 1))
X_before_scaling = X.copy()  # Store original data for comparison
X = scaler.fit_transform(X)

# Print data statistics before and after normalization
# print("Before normalization:")
# print("Min:", np.min(X_before_scaling))
# print("Max:", np.max(X_before_scaling))
# print("Mean:", np.mean(X_before_scaling))

# print("After normalization:")
# print("Min:", np.min(X))
# print("Max:", np.max(X))
# print("Mean:", np.mean(X))

# Reshape input data for CNN
X = np.reshape(X, (-1, 20, 450))  # Reshape to (num_samples, 20, 450)
X = np.expand_dims(X, axis=-1)  # Add the channel dimension: (num_samples, 20, 450, 1)


# Split the data into labeled, unlabeled, and validation sets
train_len = 0.8
initial_labeled_size = 50
X_labeled = X[:initial_labeled_size]
Y_labeled = Label_set[:initial_labeled_size]
X_unlabeled = X[initial_labeled_size:int(train_len * len(mats))]
Y_unlabeled = Label_set[initial_labeled_size:int(train_len * len(mats))]
X_val = X[int(train_len*len(mats)):, :]
Y_val = Label_set[int(train_len*len(mats)):, :]

# Expand dimensions for the input channels
X_labeled = np.expand_dims(X_labeled, axis=-1)
X_unlabeled = np.expand_dims(X_unlabeled, axis=-1)
X_val = np.expand_dims(X_val, axis=-1)

# Check the distribution of classes
# print("\nClass distribution in the labeled data:")
# unique, counts = np.unique(np.argmax(Y_labeled, axis=1), return_counts=True)
# print(dict(zip(unique, counts)))

# print("\nClass distribution in the unlabeled data:")
# unique_unlabeled, counts_unlabeled = np.unique(np.argmax(Y_unlabeled, axis=1), return_counts=True)
# print(dict(zip(unique_unlabeled, counts_unlabeled)))

# print("\nClass distribution in the validation data:")
# unique_val, counts_val = np.unique(np.argmax(Y_val, axis=1), return_counts=True)
# print(dict(zip(unique_val, counts_val)))

#reshape input to be [samples,tensor,shape(30x300)]
n=20
m=450
c=1 #number of channels

# Calculate class weights based on the distribution of labels
class_counts = {0: 30, 1: 3, 2: 14, 3: 3}
total_samples = sum(class_counts.values())
class_weights = {key: total_samples / (len(class_counts) * value) for key, value in class_counts.items()}

# Normalize the class weights to avoid large variations
max_weight = max(class_weights.values())
class_weights = {key: value / max_weight for key, value in class_weights.items()}
#print("Pesos das classes:", class_weights)

# Start the active learning cycle
image_size = (n,m,c)
iterations = 7
acquisition_size = 20
batch_size = 32
finalmodel,allhistories = active_learning_cycle(X_labeled, Y_labeled, X_unlabeled, Y_unlabeled, X_val, Y_val, batch_size, image_size, number_of_classes, iterations, acquisition_size)

# Save the final trained model
finalmodel.save('final_model.h5')
