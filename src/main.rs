use rand::Rng;
use rand::rng;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

//[image entrainement, etiquette entrainement, image test, etiquette test]

const DECALAGE_ENTETE: [usize; 4] = [16, 8, 16, 8];

const NB_CHIFFRE: [usize; 4] = [60000, 60000, 10000, 10000];

const DIM_IMAGE: usize = 28;

const T_IMAGE: usize = DIM_IMAGE * DIM_IMAGE;

const CERVEAU: [usize; 3] = [T_IMAGE, 20, 10];

const T_CERVEAU: usize = CERVEAU.len();

const T_PANIER: usize = 500;

const NB_PANIER: usize = 100;

const TEST: usize = 0; // 0 si on veut faire l'apprentissage, un entier positif sinon

const NORMALISATION: f64 = 255.;

const INTERVALLE_DEPART: f64 = 5. / T_IMAGE as f64;

const COEF_APPRENTISSAGE: f64 = 0.01;

fn lire_chiffre(sortie: &mut [u8], etiquette: bool, n: usize, test: bool) -> io::Result<()> {
    let (chemin, decalage, taille_element, nombre_elements) = match (test, etiquette) {
        (false, false) => (
            "mnist/image_entrainement",
            DECALAGE_ENTETE[0],
            T_IMAGE,
            NB_CHIFFRE[0],
        ),
        (false, true) => (
            "mnist/etiquette_entrainement",
            DECALAGE_ENTETE[1],
            1,
            NB_CHIFFRE[1],
        ),
        (true, false) => (
            "mnist/image_test",
            DECALAGE_ENTETE[2],
            T_IMAGE,
            NB_CHIFFRE[2],
        ),
        (true, true) => ("mnist/etiquette_test", DECALAGE_ENTETE[3], 1, NB_CHIFFRE[3]),
    };
    if n >= nombre_elements {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Indice {n} hors limites pour {chemin} \
                 ({nombre_elements} éléments)"
            ),
        ));
    }
    if sortie.len() != taille_element {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Tampon de {} octets fourni pour {chemin}, \
                 mais {taille_element} octets sont attendus",
                sortie.len()
            ),
        ));
    }
    let position = decalage + n * taille_element;
    let mut fichier = File::open(chemin)?;
    fichier.seek(SeekFrom::Start(position as u64))?;
    fichier.read_exact(sortie)?;
    Ok(())
}

fn affiche(n: usize, test: bool) -> io::Result<()> {
    let mut image = vec![0_u8; T_IMAGE];
    lire_chiffre(&mut image, false, n, test)?;
    println!();
    for i in 0..DIM_IMAGE {
        for j in 0..DIM_IMAGE {
            if image[DIM_IMAGE * i + j] >= 128 {
                print!("#");
            } else {
                print!(" ");
            }
        }
        println!();
    }
    let mut etiquette = [0_u8; 1];
    lire_chiffre(&mut etiquette, true, n, test)?;
    println!("Vraie valeur = {}", etiquette[0]);
    Ok(())
}

fn nom_fichier() -> String {
    let dimensions = CERVEAU
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(".");

    format!("{dimensions}.bin")
}

fn enregistrer(poids: &[Vec<f64>], biais: &[Vec<f64>]) -> io::Result<()> {
    // enregistre les poids suivis des biais
    let mut fichier = File::create(nom_fichier())?;
    for p in poids {
        for m in p {
            fichier.write_all(&m.to_le_bytes())?;
        }
    }
    for b in biais {
        for l in b {
            fichier.write_all(&l.to_le_bytes())?;
        }
    }
    Ok(())
}

fn initialise_poids() -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    // renvoie les matrices des biais (écrites ligne par ligne) suivi des listes des biais
    let mut poids: Vec<Vec<f64>> = Vec::new();
    let mut biais: Vec<Vec<f64>> = Vec::new();
    if Path::new(&nom_fichier()).exists() {
        let octets = fs::read(nom_fichier()).expect("impossible de lire le fichier du modèle");
        let p: Vec<f64> = octets
            .chunks_exact(8)
            .map(|tranche| f64::from_le_bytes(tranche.try_into().unwrap()))
            .collect();
        let mut v;
        let mut deca = 0;
        for i in 0..T_CERVEAU - 1 {
            // récupère les poids
            v = Vec::new();
            for j in 0..CERVEAU[i] * CERVEAU[i + 1] {
                v.push(p[deca + j])
            }
            deca += CERVEAU[i] * CERVEAU[i + 1];
            poids.push(v)
        }
        for i in 0..T_CERVEAU - 1 {
            // récupère les biais
            v = Vec::new();
            for j in 0..CERVEAU[i + 1] {
                v.push(p[deca + j])
            }
            deca += CERVEAU[i + 1];
            biais.push(v)
        }
    } else {
        let mut generateur = rng();
        let mut v;
        for i in 0..T_CERVEAU - 1 {
            // initialise les poids
            v = Vec::new();
            for _ in 0..CERVEAU[i] * CERVEAU[i + 1] {
                v.push(generateur.random_range(-INTERVALLE_DEPART..=INTERVALLE_DEPART))
            }
            poids.push(v)
        }
        for i in 0..T_CERVEAU - 1 {
            // initialise les biais
            v = Vec::new();
            for _ in 0..CERVEAU[i + 1] {
                v.push(generateur.random_range(-INTERVALLE_DEPART..=INTERVALLE_DEPART))
            }
            biais.push(v)
        }
    }
    (poids, biais)
}

fn retro_propa(poids: &mut [Vec<f64>], biais: &mut [Vec<f64>]) -> io::Result<()> {
    let mut dpoids = Vec::new(); // futur gradient pour les poids
    let mut dbiais = Vec::new(); // futur gradient pour les biais
    for i in 0..T_CERVEAU - 1 {
        // intialise les gradients
        dpoids.push(vec![0.; CERVEAU[i] * CERVEAU[i + 1]]);
        dbiais.push(vec![0.; CERVEAU[i + 1]]);
    }
    // mémorise l'état du reseau pour éviter des calcules redondants
    let mut reseau = Vec::new();
    let mut reseau_acti = Vec::new();
    let mut dneuronne = Vec::new(); // influence de chaque neuronne sur le résultat final
    for &taille_couche in &CERVEAU {
        reseau.push(vec![0.; taille_couche]);
        reseau_acti.push(vec![0.; taille_couche]);
        dneuronne.push(vec![0.; taille_couche])
    }
    let mut image = vec![0; T_IMAGE]; // image que l'on teste
    let mut verite = [0_u8; 1]; // ce qu'on est sensé trouver
    let mut generateur = rng();
    println!();
    for pourcentage in 0..NB_PANIER {
        // pour chaque panier de test
        println!("Apprentissage = {} %", 100 * pourcentage / NB_PANIER);
        for _ in 0..T_PANIER {
            // pour chaque image dans le panier
            let id_image = generateur.random_range(0..NB_CHIFFRE[0]);
            lire_chiffre(&mut image, false, id_image, false)?;
            lire_chiffre(&mut verite, true, id_image, false)?;
            prediction_entrainement(poids, biais, &image, &mut reseau, &mut reseau_acti);
            let veri = verite[0] as usize;
            // calcule dneuronne
            for i in 0..CERVEAU[T_CERVEAU - 1] {
                if i != veri {
                    dneuronne[T_CERVEAU - 1][i] = reseau_acti[T_CERVEAU - 1][i]
                } else {
                    dneuronne[T_CERVEAU - 1][i] = reseau_acti[T_CERVEAU - 1][i] - 1.
                }
            }
            for i in 0..T_CERVEAU - 2 {
                // pour chaque couche
                for j in 0..CERVEAU[T_CERVEAU - 2 - i] {
                    // pour chaque neuronne dans cette couche
                    let mut influence_neuro = 0.;
                    for k in 0..CERVEAU[T_CERVEAU - 1 - i] {
                        // on calcule l'importance du neuronne dans le résultat final
                        influence_neuro += poids[T_CERVEAU - 2 - i]
                            [k * CERVEAU[T_CERVEAU - 2 - i] + j]
                            * dactivation(reseau[T_CERVEAU - 1 - i][k])
                            * dneuronne[T_CERVEAU - 1 - i][k]
                    }
                    dneuronne[T_CERVEAU - 2 - i][j] = influence_neuro
                }
            }
            // calcule le gradient
            for i in 0..T_CERVEAU - 1 {
                for j in 0..CERVEAU[i + 1] {
                    dbiais[i][j] += dactivation(reseau[i + 1][j]) * dneuronne[i + 1][j];
                    for k in 0..CERVEAU[i] {
                        dpoids[i][j * CERVEAU[i] + k] +=
                            reseau_acti[i][k] * dactivation(reseau[i + 1][j]) * dneuronne[i + 1][j]
                    }
                }
            }
        }
        // met à jour les poids et les biais
        for i in 0..poids.len() {
            for j in 0..poids[i].len() {
                poids[i][j] -= COEF_APPRENTISSAGE * dpoids[i][j] / T_PANIER as f64
            }
        }
        for i in 0..biais.len() {
            for j in 0..biais[i].len() {
                biais[i][j] -= COEF_APPRENTISSAGE * dbiais[i][j] / T_PANIER as f64
            }
        }
        dbiais = dbiais
            .iter()
            .map(|v| v.iter().map(|_| 0.).collect::<Vec<f64>>())
            .collect();
        dpoids = dpoids
            .iter()
            .map(|v| v.iter().map(|_| 0.).collect::<Vec<f64>>())
            .collect()
    }
    println!("Apprentissage = 100 %");
    println!();
    Ok(())
}

// fn activation(v:f64) -> f64 {
//     max(0.,v)
// }
// fn dactivation(v:f64) -> f64 {
//     if v <= 0. {return 0.}
//     1.
// }

fn activation(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

fn dactivation(v: f64) -> f64 {
    let a = activation(v);
    a * (1.0 - a)
}

fn prediction_entrainement(
    poids: &[Vec<f64>],
    biais: &[Vec<f64>],
    image: &[u8],
    reseau: &mut [Vec<f64>],
    reseau_acti: &mut [Vec<f64>],
) {
    // renvoie l'état de tout le réseau pour une image donnée
    for i in 0..image.len() {
        reseau[0][i] = image[i] as f64 / NORMALISATION - 0.5;
        reseau_acti[0][i] = image[i] as f64 / NORMALISATION - 0.5
    }
    let mut somme;
    for i in 0..T_CERVEAU - 1 {
        // pour chaque couche
        for j in 0..CERVEAU[i + 1] {
            // pour chaque neuronne calcule les dépendances
            somme = 0.;
            for k in 0..CERVEAU[i] {
                somme += poids[i][j * CERVEAU[i] + k] * reseau_acti[i][k]
            }
            reseau[i + 1][j] = somme + biais[i][j];
            reseau_acti[i + 1][j] = activation(reseau[i + 1][j])
        }
    }
}

fn prediction(poids: &[Vec<f64>], biais: &[Vec<f64>], image: &[u8]) -> Vec<f64> {
    // renvoie la probabilité pour chaque neuronne de la sortie que ce soit l'heureux élu
    let mut image64 = image
        .iter()
        .map(|&pixel| pixel as f64 / NORMALISATION - 0.5)
        .collect::<Vec<_>>(); // image (au sens mathématique) de l'image par une couche de neurones
    let mut somme;
    for i in 0..T_CERVEAU - 1 {
        // pour chaque couche
        let mut image2: Vec<f64> = vec![0.; CERVEAU[i + 1]];
        for j in 0..CERVEAU[i + 1] {
            // pour chaque neuronne calcule les dépendances
            somme = 0.;
            for k in 0..CERVEAU[i] {
                somme += poids[i][j * CERVEAU[i] + k] * image64[k]
            }
            image2[j] = activation(somme + biais[i][j]); // ajout du biais et de la fonction d'activation
        }
        image64 = image2
    }
    image64
}

fn resultat(predic: &[f64]) -> usize {
    // renvoie l'indice du neuronne de la dernière couche qui a le plus grand indice de confiance
    let mut maxi = (0, -1.);
    for (i, &valeur) in predic.iter().enumerate() {
        if valeur > maxi.1 {
            maxi = (i, valeur)
        }
    }
    maxi.0
}

fn test(poids: &[Vec<f64>], biais: &[Vec<f64>], nb_test: usize) -> io::Result<()> {
    let mut generateur = rng();
    let mut image = vec![0; T_IMAGE]; // image que l'on teste
    let mut verite = [0_u8; 1]; // ce qu'on est sensé trouver
    let mut reseau = Vec::new();
    let mut reseau_acti = Vec::new();
    for &taille_couche in &CERVEAU {
        reseau.push(vec![0.; taille_couche]);
        reseau_acti.push(vec![0.; taille_couche]);
    }
    for _ in 0..nb_test {
        let id_image = generateur.random_range(0..NB_CHIFFRE[2]);
        lire_chiffre(&mut image, false, id_image, true)?;
        lire_chiffre(&mut verite, true, id_image, true)?;
        let predic = prediction(poids, biais, &image);
        prediction_entrainement(poids, biais, &image, &mut reseau, &mut reseau_acti);
        // println!("{:?}",reseau);
        affiche(id_image, true)?;
        println!("Valeur prédie = {}", resultat(&predic));
        for i in 0..10 {
            print!("{} ", i)
        }
        println!();
        for valeur in predic.iter().take(10) {
            print!("{valeur} ")
        }
        println!();
        println!();
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let (mut poids, mut biais) = initialise_poids();
    if TEST != 0 {
        test(&poids, &biais, TEST)?;
    } else {
        retro_propa(&mut poids, &mut biais)?;
        test(&poids, &biais, 10)?;
    }
    enregistrer(&poids, &biais)?;
    Ok(())
}
