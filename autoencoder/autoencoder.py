import os
import numpy as np
import keras
from keras import layers
from keras import ops

#features per evento
input_dim=56

#latent space
latent_dim=8


#definisco la classe che usa z_mean e z_log_var per generare il vettore latente z. 
class Sampling(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seed_generator = keras.random.SeedGenerator(1337)

    def call(self, inputs):
        z_mean, z_log_var= inputs
        
        #selezioni numero di eventi 
        batch=ops.shape(z_mean)[0]
        #seleziono n di dimensioni latenti 
        dim=ops.shape(z_mean)[1]
        
        #genero matrice di numeri casuali da una distribuzione normale con le stesse dimensioni di z_mean
        epsilon = keras.random.normal(shape=(batch, dim),
                                      seed=self.seed_generator)
        
        #reparametrizatin trick formula
        return z_mean + ops.exp(0.5*z_log_var) * epsilon 



#test data --> 5 eventi artificiali, con 56 features
z_test=np.random.random((5,8)).astype("float32")

########################################################
# ENCODER #
######################################################

#input --> la rete riceve un vettore contenenete 56 valori per ogni evento
encoder_inputs=keras.Input(shape=(input_dim,), name="encoder_input")


#costruzione 1° layer--> riceve 56 numeri e ne produce 32 - funzione relu con pesi e bias
x = layers.Dense(32, activation="relu")(encoder_inputs)

#costruzione 2° layer --> usiamo l'output di prima come input
x = layers.Dense(16, activation="relu")(x)

#definisco media e varianza--> la distribuzione latente è una gaussiana con matrice di covarianza diagonale
z_mean=layers.Dense(latent_dim,name="z_mean")(x)
z_log_var=layers.Dense(latent_dim, name="z_log_var")(x)

z = Sampling()([z_mean, z_log_var])

#creo  il modello
encoder= keras.Model(inputs=encoder_inputs,
                     outputs=[z_mean, z_log_var, x],
                     name="encoder")


encoder.summary()


############################################################
# DECODER #
###########################################################

#definisco input del decoder --> per ogni evento, ricevera un vettore composto da 8 valori
latent_inputs = keras.Input(shape=(latent_dim,))

#1° layer --> riceve 8 valori e ne produce 64: ogni neurone calcola una combinazione lin degli input, aggiunge un bias e applica relu
x = layers.Dense(64, activation="relu")(latent_inputs)

#2° layer --> passiamo da 64 a 32 neuroni 
x = layers.Dense(32, activation="relu")(x)

#livello di output--> produce 56 valori, uno per ogni variabile originale
decoder_outputs = layers.Dense(input_dim, activation="linear")(x)

#creazione modello
decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")

decoder.summary()


x_rec=decoder(z_test)
print("Shape input dec:",  z_test.shape)
print("Shape out_put dec:", x_rec.shape)
