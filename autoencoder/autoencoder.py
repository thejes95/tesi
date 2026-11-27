import os
import numpy as np
import keras
from keras import layers
from keras import ops
import tensorflow as tf
import matplotlib
import matplotlib.pyplot as plt

#features per evento
input_dim=56

#latent space
latent_dim=8


###########################################################
# DEFINIZIONE CLASSI #
###########################################################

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


#deinisco la classe VAE
class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)

        self.encoder=encoder
        self.decoder=decoder
        
        #calcola la media dei valori della loss resgistrati durante l'addestramento --> 3 trackers perchè: L_tot = L_rec + betaL_kl
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")

        self.rec_loss_tracker = keras.metrics.Mean(name="rec_loss")

        self.kl_loss_tracker=keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker,
                self.rec_loss_tracker,
                self.kl_loss_tracker,]

     
    #definisce cosa deve succedere ad ogni step di addestramento
    def train_step(self, data):

        #GradientTape ci fa ottenere le derivate attraverso la differenziazione automatica
        with tf.GradientTape() as tape:

            ###FORWARD PROPAGATION### 
            #--> encoder riceve x (dim=256x8) e rstituisce 3 tensori || training = true --> modello in modalità addestramento
            z_mean, z_log_var, z = self.encoder(data, training=True)

            #passo il vettore latente z al decoder --> da dim=256x8 --> dim=256x56
            reconstruction = self.decoder(z, training = True)

            #sottraiamo le variabili ricostruite da quelle originali, eleviamo al quadrato la differenza, sommiamo gli errori sulle variaibli di ciascun evento
            #infine calcoliamo la media dei diversi eventi presenti nella batch
            reconstruction_loss =ops.mean(ops.sum(ops.square(data- reconstruction), axis = 1))

            #formula per kl divergence: confronto tra distribuzione normale multidimensionale e una normale standard
            kl_loss = -0.5* ( 1 + z_log_var - ops.square(z_mean) - ops.exp(z_log_var))

            #somma dei contributi delle 8 dimensioni latenti e calcoliamo la media sul batch
            kl_loss = ops.mean(ops.sum(kl_loss, axis=1))

            total_loss= reconstruction_loss + kl_loss


        ###BACKWARD PROPAGATION###
        #tape.gradient calcola le derovate della loss (vogliamo minimizzare total_loss), self.trainable_weights = contiene i pesi e i bias del VAE
        grads = tape.gradient(total_loss, self.trainable_weights)

        #aggiornamento dei pesi con optimizer: utilizza i gradienti per decidere come aggiornare i pesi
        self.optimizer.apply_gradients(zip(grads,self.trainable_weights))

        #aggiorniamo i loss tracker: monitorano l'andamento dell'addestramento
        self.total_loss_tracker.update_state(total_loss)
        self.rec_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        
        #questo dizionario permette a keras di mostrare le metriche duranti i fit()
        return {"loss": self.total_loss_tracker.result(),
                "reconstruction_loss": self.rec_loss_tracker.result(),
                "kl_loss": self.kl_loss_tracker.result()}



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
                     outputs=[z_mean, z_log_var, z],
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



##########################################
# VAE #
#########################################
vae= VAE(encoder, decoder)

vae.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001))

# ==========================================
# TEST DATASET
# ==========================================

x_train_test = np.random.random(
    (1000, input_dim)
).astype("float32")

print("Shape training dataset:", x_train_test.shape)

# ==========================================
# TEST TRAINING
# ==========================================

history = vae.fit(
    x_train_test,
    epochs=10,
    batch_size=32)

total_loss=history.history["loss"]
reconstruction_loss=history.history["reconstruction_loss"]
kl_loss=history.history["kl_loss"]
epochs=range(1, len(total_loss) +1)


# ==========================================
# LEARNING CURVES
# ==========================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Total loss
axes[0].plot(
    epochs, total_loss,
    color="blue", marker="o"
)
axes[0].set_title("Total Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(alpha=0.3)

# Reconstruction loss
axes[1].plot(
    epochs, reconstruction_loss,
    color="green", marker="o"
)
axes[1].set_title("Reconstruction Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].grid(alpha=0.3)

# KL divergence
axes[2].plot(
    epochs, kl_loss,
    color="red", marker="o"
)
axes[2].set_title("KL Divergence")
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("Loss")
axes[2].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "learning_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

