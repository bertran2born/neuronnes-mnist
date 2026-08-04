use rand::rng;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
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

const SEED: u64 = 42;
const TRAIN_COUNT: usize = 55_000;
const VALIDATION_COUNT: usize = 5_000;

#[derive(Debug)]
struct Dataset {
    images: Vec<u8>,
    labels: Vec<u8>,
}

impl Dataset {
    fn load(image_path: &str, label_path: &str) -> io::Result<Self> {
        let image_bytes = fs::read(image_path)?;
        let label_bytes = fs::read(label_path)?;
        Self::from_idx_bytes(&image_bytes, &label_bytes)
    }

    fn from_idx_bytes(image_bytes: &[u8], label_bytes: &[u8]) -> io::Result<Self> {
        fn u32_header(bytes: &[u8], offset: usize, description: &str) -> io::Result<u32> {
            let field = bytes.get(offset..offset + 4).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("truncated IDX {description} header"),
                )
            })?;
            Ok(u32::from_be_bytes(
                field.try_into().expect("four-byte field"),
            ))
        }

        let image_magic = u32_header(image_bytes, 0, "image")?;
        let image_count = u32_header(image_bytes, 4, "image")? as usize;
        let rows = u32_header(image_bytes, 8, "image")? as usize;
        let columns = u32_header(image_bytes, 12, "image")? as usize;
        let label_magic = u32_header(label_bytes, 0, "label")?;
        let label_count = u32_header(label_bytes, 4, "label")? as usize;
        if image_magic != 2051 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid image magic {image_magic}, expected 2051"),
            ));
        }
        if label_magic != 2049 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid label magic {label_magic}, expected 2049"),
            ));
        }
        if image_count != label_count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("image count {image_count} differs from label count {label_count}"),
            ));
        }
        if (rows, columns) != (DIM_IMAGE, DIM_IMAGE) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid image dimensions {rows}x{columns}, expected 28x28"),
            ));
        }
        let image_data_len = image_count.checked_mul(T_IMAGE).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "IDX image length overflow")
        })?;
        let expected_image_len = 16_usize.checked_add(image_data_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "IDX image length overflow")
        })?;
        let expected_label_len = 8_usize.checked_add(label_count).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "IDX label length overflow")
        })?;
        if image_bytes.len() != expected_image_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid image file length {}, expected {expected_image_len}",
                    image_bytes.len()
                ),
            ));
        }
        if label_bytes.len() != expected_label_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid label file length {}, expected {expected_label_len}",
                    label_bytes.len()
                ),
            ));
        }
        let labels = label_bytes[8..].to_vec();
        if let Some((index, &label)) = labels.iter().enumerate().find(|(_, label)| **label > 9) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("label {label} at index {index} is outside 0..=9"),
            ));
        }
        Ok(Self {
            images: image_bytes[16..].to_vec(),
            labels,
        })
    }

    fn len(&self) -> usize {
        self.labels.len()
    }

    fn image(&self, index: usize) -> io::Result<&[u8]> {
        if index >= self.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "image index {index} outside dataset of length {}",
                    self.len()
                ),
            ));
        }
        let start = index * T_IMAGE;
        Ok(&self.images[start..start + T_IMAGE])
    }

    fn label(&self, index: usize) -> io::Result<u8> {
        self.labels.get(index).copied().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "label index {index} outside dataset of length {}",
                    self.len()
                ),
            )
        })
    }
}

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

#[derive(Clone, Copy)]
enum Initialisation {
    Legacy,
    Xavier,
}

fn initialise_poids_frais(
    seed: u64,
    initialisation: Initialisation,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut generateur = StdRng::seed_from_u64(seed);
    let poids = (0..T_CERVEAU - 1)
        .map(|i| {
            let limite = match initialisation {
                Initialisation::Legacy => INTERVALLE_DEPART,
                Initialisation::Xavier => (6.0 / (CERVEAU[i] + CERVEAU[i + 1]) as f64).sqrt(),
            };
            (0..CERVEAU[i] * CERVEAU[i + 1])
                .map(|_| generateur.random_range(-limite..=limite))
                .collect()
        })
        .collect();
    let biais = (0..T_CERVEAU - 1)
        .map(|i| {
            (0..CERVEAU[i + 1])
                .map(|_| match initialisation {
                    Initialisation::Legacy => {
                        generateur.random_range(-INTERVALLE_DEPART..=INTERVALLE_DEPART)
                    }
                    Initialisation::Xavier => 0.0,
                })
                .collect()
        })
        .collect();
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

fn retro_propa_deterministe(
    poids: &mut [Vec<f64>],
    biais: &mut [Vec<f64>],
    seed: u64,
    donnees: &Dataset,
) -> io::Result<()> {
    let mut dpoids = CERVEAU
        .windows(2)
        .map(|couche| vec![0.0; couche[0] * couche[1]])
        .collect::<Vec<_>>();
    let mut dbiais = CERVEAU[1..]
        .iter()
        .map(|&taille| vec![0.0; taille])
        .collect::<Vec<_>>();
    let mut reseau = CERVEAU
        .iter()
        .map(|&taille| vec![0.0; taille])
        .collect::<Vec<_>>();
    let mut reseau_acti = reseau.clone();
    let mut dneuronne = reseau.clone();
    let mut generateur = StdRng::seed_from_u64(seed);

    for _ in 0..NB_PANIER {
        for _ in 0..T_PANIER {
            let id_image = generateur.random_range(0..TRAIN_COUNT);
            let image = donnees.image(id_image)?;
            let cible = donnees.label(id_image)? as usize;
            prediction_entrainement(poids, biais, image, &mut reseau, &mut reseau_acti);
            for (i, delta) in dneuronne[T_CERVEAU - 1].iter_mut().enumerate() {
                *delta = reseau_acti[T_CERVEAU - 1][i] - usize::from(i == cible) as f64;
            }
            for i in 0..T_CERVEAU - 2 {
                let couche = T_CERVEAU - 2 - i;
                for j in 0..CERVEAU[couche] {
                    dneuronne[couche][j] = (0..CERVEAU[couche + 1])
                        .map(|k| {
                            poids[couche][k * CERVEAU[couche] + j]
                                * dactivation(reseau[couche + 1][k])
                                * dneuronne[couche + 1][k]
                        })
                        .sum();
                }
            }
            for i in 0..T_CERVEAU - 1 {
                for j in 0..CERVEAU[i + 1] {
                    let delta = dactivation(reseau[i + 1][j]) * dneuronne[i + 1][j];
                    dbiais[i][j] += delta;
                    for k in 0..CERVEAU[i] {
                        dpoids[i][j * CERVEAU[i] + k] += reseau_acti[i][k] * delta;
                    }
                }
            }
        }
        for (parametres, gradient) in poids.iter_mut().zip(&mut dpoids) {
            for (parametre, derivee) in parametres.iter_mut().zip(gradient.iter_mut()) {
                *parametre -= COEF_APPRENTISSAGE * *derivee / T_PANIER as f64;
                *derivee = 0.0;
            }
        }
        for (parametres, gradient) in biais.iter_mut().zip(&mut dbiais) {
            for (parametre, derivee) in parametres.iter_mut().zip(gradient.iter_mut()) {
                *parametre -= COEF_APPRENTISSAGE * *derivee / T_PANIER as f64;
                *derivee = 0.0;
            }
        }
    }
    Ok(())
}

fn evaluer_baseline(
    poids: &[Vec<f64>],
    biais: &[Vec<f64>],
    nom: &str,
    debut: usize,
    nombre: usize,
    donnees: &Dataset,
) -> io::Result<()> {
    let mut perte = 0.0;
    let mut corrects = 0_usize;
    let mut sorties_finies = true;
    let mut ecart_somme_max = 0.0_f64;
    for index in debut..debut + nombre {
        let image = donnees.image(index)?;
        let etiquette = donnees.label(index)? as usize;
        let sortie = prediction(poids, biais, image);
        sorties_finies &= sortie.iter().all(|valeur| valeur.is_finite());
        ecart_somme_max = ecart_somme_max.max((sortie.iter().sum::<f64>() - 1.0).abs());
        corrects += usize::from(resultat(&sortie) == etiquette);
        perte += sortie
            .iter()
            .enumerate()
            .map(|(classe, &valeur)| {
                let cible = usize::from(classe == etiquette) as f64;
                0.5 * (valeur - cible).powi(2)
            })
            .sum::<f64>();
    }
    println!(
        "{nom:>10} | loss {:.6} | acc {:>6.2}% | {corrects}/{nombre} | finite {sorties_finies} | max |sum-1| {:.6}",
        perte / nombre as f64,
        100.0 * corrects as f64 / nombre as f64,
        ecart_somme_max
    );
    Ok(())
}

fn baseline(initialisation: Initialisation) -> io::Result<()> {
    let debut = std::time::Instant::now();
    let entrainement = Dataset::load("mnist/image_entrainement", "mnist/etiquette_entrainement")?;
    let test = Dataset::load("mnist/image_test", "mnist/etiquette_test")?;
    let (mut poids, mut biais) = initialise_poids_frais(SEED, initialisation);
    match initialisation {
        Initialisation::Legacy => println!(
            "baseline fresh | seed {SEED} | sigmoid + squared error | init ±{INTERVALLE_DEPART:.8}"
        ),
        Initialisation::Xavier => println!(
            "xavier fresh | seed {SEED} | sigmoid + squared error | limits ±{:.8}, ±{:.8} | zero biases",
            (6.0 / (CERVEAU[0] + CERVEAU[1]) as f64).sqrt(),
            (6.0 / (CERVEAU[1] + CERVEAU[2]) as f64).sqrt()
        ),
    }
    evaluer_baseline(&poids, &biais, "initial", 0, NB_CHIFFRE[2], &test)?;
    let poids_initiaux = poids.clone();
    retro_propa_deterministe(&mut poids, &mut biais, SEED, &entrainement)?;
    let gradient_non_nul = poids
        .iter()
        .flatten()
        .zip(poids_initiaux.iter().flatten())
        .any(|(apres, avant)| apres != avant);
    println!("parameters changed (nonzero accumulated gradient): {gradient_non_nul}");
    evaluer_baseline(&poids, &biais, "train", 0, TRAIN_COUNT, &entrainement)?;
    evaluer_baseline(
        &poids,
        &biais,
        "validation",
        TRAIN_COUNT,
        VALIDATION_COUNT,
        &entrainement,
    )?;
    evaluer_baseline(&poids, &biais, "test", 0, NB_CHIFFRE[2], &test)?;
    println!("runtime {:.3}s", debut.elapsed().as_secs_f64());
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
    match std::env::args().nth(1).as_deref() {
        Some("baseline") => return baseline(Initialisation::Legacy),
        Some("xavier-baseline") => return baseline(Initialisation::Xavier),
        _ => {}
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_idx() -> (Vec<u8>, Vec<u8>) {
        let mut images = Vec::with_capacity(16 + T_IMAGE);
        images.extend_from_slice(&2051_u32.to_be_bytes());
        images.extend_from_slice(&1_u32.to_be_bytes());
        images.extend_from_slice(&(DIM_IMAGE as u32).to_be_bytes());
        images.extend_from_slice(&(DIM_IMAGE as u32).to_be_bytes());
        images.extend(std::iter::repeat_n(127, T_IMAGE));
        let mut labels = Vec::with_capacity(9);
        labels.extend_from_slice(&2049_u32.to_be_bytes());
        labels.extend_from_slice(&1_u32.to_be_bytes());
        labels.push(7);
        (images, labels)
    }

    #[test]
    fn idx_loader_rejects_malformed_headers() {
        let (mut images, labels) = valid_idx();
        images[0..4].copy_from_slice(&123_u32.to_be_bytes());
        let error = Dataset::from_idx_bytes(&images, &labels).unwrap_err();
        assert!(error.to_string().contains("invalid image magic"));
    }

    #[test]
    fn idx_loader_rejects_incorrect_lengths() {
        let (mut images, labels) = valid_idx();
        images.pop();
        let error = Dataset::from_idx_bytes(&images, &labels).unwrap_err();
        assert!(error.to_string().contains("invalid image file length"));

        let (images, mut labels) = valid_idx();
        labels.push(0);
        let error = Dataset::from_idx_bytes(&images, &labels).unwrap_err();
        assert!(error.to_string().contains("invalid label file length"));
    }

    #[test]
    fn idx_loader_rejects_invalid_labels() {
        let (images, mut labels) = valid_idx();
        labels[8] = 10;
        let error = Dataset::from_idx_bytes(&images, &labels).unwrap_err();
        assert!(error.to_string().contains("outside 0..=9"));
    }

    #[test]
    fn dataset_access_rejects_out_of_range_indices() {
        let (images, labels) = valid_idx();
        let dataset = Dataset::from_idx_bytes(&images, &labels).unwrap();
        assert_eq!(dataset.image(0).unwrap().len(), T_IMAGE);
        assert_eq!(dataset.label(0).unwrap(), 7);
        assert_eq!(
            dataset.image(1).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            dataset.label(1).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
}
