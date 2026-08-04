use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};

const DIM_IMAGE: usize = 28;
const T_IMAGE: usize = DIM_IMAGE * DIM_IMAGE;
const T_CACHEE: usize = 20;
const T_SORTIE: usize = 10;

const NB_ENTRAINEMENT: usize = 60_000;
const NB_TEST: usize = 10_000;
const EPOQUES: usize = 10;
const TAILLE_LOT: usize = 64;
const TAUX_APPRENTISSAGE: f64 = 0.1;
const GRAINE: u64 = 42;

const FICHIER_MODELE: &str = "784.20.10.softmax-minimal.bin";

// Lit exactement une image ou une etiquette dans les fichiers IDX de MNIST.
// Cette fonction reste volontairement proche de l'implementation originale.
fn lire_chiffre(sortie: &mut [u8], etiquette: bool, index: usize, test: bool) -> io::Result<()> {
    let (chemin, entete, taille_element, nombre_elements) = match (test, etiquette) {
        (false, false) => ("mnist/image_entrainement", 16, T_IMAGE, NB_ENTRAINEMENT),
        (false, true) => ("mnist/etiquette_entrainement", 8, 1, NB_ENTRAINEMENT),
        (true, false) => ("mnist/image_test", 16, T_IMAGE, NB_TEST),
        (true, true) => ("mnist/etiquette_test", 8, 1, NB_TEST),
    };

    if index >= nombre_elements {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("indice {index} hors limites pour {chemin}"),
        ));
    }
    if sortie.len() != taille_element {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "tampon de {} octets, mais {taille_element} octets attendus pour {chemin}",
                sortie.len()
            ),
        ));
    }

    let position = entete + index * taille_element;
    let mut fichier = File::open(chemin)?;
    fichier.seek(SeekFrom::Start(position as u64))?;
    fichier.read_exact(sortie)
}

// Initialisation Xavier, calculee separement pour chaque couche.
fn initialiser() -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut generateur = StdRng::seed_from_u64(GRAINE);
    let dimensions = [T_IMAGE, T_CACHEE, T_SORTIE];
    let mut poids = Vec::new();
    let mut biais = Vec::new();

    for couche in 0..dimensions.len() - 1 {
        let entree = dimensions[couche];
        let sortie = dimensions[couche + 1];
        let limite = (6.0 / (entree + sortie) as f64).sqrt();

        poids.push(
            (0..entree * sortie)
                .map(|_| generateur.random_range(-limite..=limite))
                .collect(),
        );
        biais.push(vec![0.0; sortie]);
    }

    (poids, biais)
}

fn sigmoid(valeur: f64) -> f64 {
    if valeur >= 0.0 {
        1.0 / (1.0 + (-valeur).exp())
    } else {
        let exponentielle = valeur.exp();
        exponentielle / (1.0 + exponentielle)
    }
}

// Transforme les dix logits en probabilites dont la somme vaut 1.
fn softmax(valeurs: &mut [f64]) {
    let maximum = valeurs.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let mut somme = 0.0;
    for valeur in valeurs.iter_mut() {
        *valeur = (*valeur - maximum).exp();
        somme += *valeur;
    }
    for valeur in valeurs {
        *valeur /= somme;
    }
}

// Propagation avant : sigmoid uniquement dans la couche cachee,
// puis logits + softmax dans la couche de sortie.
fn propagation(
    poids: &[Vec<f64>],
    biais: &[Vec<f64>],
    image: &[u8],
    entree: &mut [f64],
    cachee: &mut [f64],
    probabilites: &mut [f64],
) {
    for (valeur, &pixel) in entree.iter_mut().zip(image) {
        *valeur = pixel as f64 / 255.0 - 0.5;
    }

    for neurone in 0..T_CACHEE {
        let mut somme = biais[0][neurone];
        for index in 0..T_IMAGE {
            somme += poids[0][neurone * T_IMAGE + index] * entree[index];
        }
        cachee[neurone] = sigmoid(somme);
    }

    for classe in 0..T_SORTIE {
        let mut somme = biais[1][classe];
        for neurone in 0..T_CACHEE {
            somme += poids[1][classe * T_CACHEE + neurone] * cachee[neurone];
        }
        probabilites[classe] = somme;
    }
    softmax(probabilites);
}

fn classe_predite(probabilites: &[f64]) -> usize {
    probabilites
        .iter()
        .enumerate()
        .max_by(|gauche, droite| gauche.1.total_cmp(droite.1))
        .map_or(0, |(index, _)| index)
}

fn entropie_croisee(probabilites: &[f64], cible: usize) -> f64 {
    -probabilites[cible].max(f64::MIN_POSITIVE).ln()
}

fn mettre_gradients_a_zero(dpoids: &mut [Vec<f64>], dbiais: &mut [Vec<f64>]) {
    for gradient in dpoids {
        gradient.fill(0.0);
    }
    for gradient in dbiais {
        gradient.fill(0.0);
    }
}

// Retropropagation de softmax + entropie croisee.
// Le delta de sortie est directement probabilite - cible : il ne faut pas
// le multiplier par une derivee de sigmoid.
fn accumuler_gradients(
    poids: &[Vec<f64>],
    entree: &[f64],
    cachee: &[f64],
    probabilites: &[f64],
    cible: usize,
    dpoids: &mut [Vec<f64>],
    dbiais: &mut [Vec<f64>],
) {
    let mut delta_sortie = [0.0; T_SORTIE];
    delta_sortie.copy_from_slice(probabilites);
    delta_sortie[cible] -= 1.0;

    for classe in 0..T_SORTIE {
        let delta = delta_sortie[classe];
        dbiais[1][classe] += delta;
        for neurone in 0..T_CACHEE {
            dpoids[1][classe * T_CACHEE + neurone] += delta * cachee[neurone];
        }
    }

    for neurone in 0..T_CACHEE {
        let mut propage = 0.0;
        for classe in 0..T_SORTIE {
            propage += poids[1][classe * T_CACHEE + neurone] * delta_sortie[classe];
        }

        let activation = cachee[neurone];
        let delta = propage * activation * (1.0 - activation);
        dbiais[0][neurone] += delta;

        for index in 0..T_IMAGE {
            dpoids[0][neurone * T_IMAGE + index] += delta * entree[index];
        }
    }
}

fn appliquer_gradients(
    poids: &mut [Vec<f64>],
    biais: &mut [Vec<f64>],
    dpoids: &[Vec<f64>],
    dbiais: &[Vec<f64>],
    taille_lot: usize,
) {
    let facteur = TAUX_APPRENTISSAGE / taille_lot as f64;

    for couche in 0..poids.len() {
        for (parametre, gradient) in poids[couche].iter_mut().zip(&dpoids[couche]) {
            *parametre -= facteur * gradient;
        }
        for (parametre, gradient) in biais[couche].iter_mut().zip(&dbiais[couche]) {
            *parametre -= facteur * gradient;
        }
    }
}

fn entrainer(poids: &mut [Vec<f64>], biais: &mut [Vec<f64>]) -> io::Result<()> {
    let mut generateur = StdRng::seed_from_u64(GRAINE + 1);
    let mut indices = (0..NB_ENTRAINEMENT).collect::<Vec<_>>();

    let mut image = vec![0_u8; T_IMAGE];
    let mut etiquette = [0_u8; 1];
    let mut entree = vec![0.0; T_IMAGE];
    let mut cachee = vec![0.0; T_CACHEE];
    let mut probabilites = vec![0.0; T_SORTIE];

    let mut dpoids = vec![
        vec![0.0; T_IMAGE * T_CACHEE],
        vec![0.0; T_CACHEE * T_SORTIE],
    ];
    let mut dbiais = vec![vec![0.0; T_CACHEE], vec![0.0; T_SORTIE]];

    for epoque in 0..EPOQUES {
        indices.shuffle(&mut generateur);
        let mut perte = 0.0;
        let mut correctes = 0;

        for lot in indices.chunks(TAILLE_LOT) {
            mettre_gradients_a_zero(&mut dpoids, &mut dbiais);

            for &index in lot {
                lire_chiffre(&mut image, false, index, false)?;
                lire_chiffre(&mut etiquette, true, index, false)?;
                let cible = etiquette[0] as usize;

                propagation(
                    poids,
                    biais,
                    &image,
                    &mut entree,
                    &mut cachee,
                    &mut probabilites,
                );

                perte += entropie_croisee(&probabilites, cible);
                correctes += usize::from(classe_predite(&probabilites) == cible);

                accumuler_gradients(
                    poids,
                    &entree,
                    &cachee,
                    &probabilites,
                    cible,
                    &mut dpoids,
                    &mut dbiais,
                );
            }

            appliquer_gradients(poids, biais, &dpoids, &dbiais, lot.len());
        }

        println!(
            "epoque {:>2}/{EPOQUES} | perte {:.4} | exactitude {:>6.2}%",
            epoque + 1,
            perte / NB_ENTRAINEMENT as f64,
            100.0 * correctes as f64 / NB_ENTRAINEMENT as f64,
        );
    }

    Ok(())
}

fn evaluer(poids: &[Vec<f64>], biais: &[Vec<f64>]) -> io::Result<()> {
    let mut image = vec![0_u8; T_IMAGE];
    let mut etiquette = [0_u8; 1];
    let mut entree = vec![0.0; T_IMAGE];
    let mut cachee = vec![0.0; T_CACHEE];
    let mut probabilites = vec![0.0; T_SORTIE];
    let mut perte = 0.0;
    let mut correctes = 0;

    for index in 0..NB_TEST {
        lire_chiffre(&mut image, false, index, true)?;
        lire_chiffre(&mut etiquette, true, index, true)?;
        let cible = etiquette[0] as usize;

        propagation(
            poids,
            biais,
            &image,
            &mut entree,
            &mut cachee,
            &mut probabilites,
        );

        perte += entropie_croisee(&probabilites, cible);
        correctes += usize::from(classe_predite(&probabilites) == cible);
    }

    println!(
        "test | perte {:.6} | exactitude {:.2}% | {correctes}/{NB_TEST}",
        perte / NB_TEST as f64,
        100.0 * correctes as f64 / NB_TEST as f64,
    );

    Ok(())
}

fn enregistrer(poids: &[Vec<f64>], biais: &[Vec<f64>]) -> io::Result<()> {
    let mut fichier = File::create(FICHIER_MODELE)?;
    for valeur in poids.iter().flatten().chain(biais.iter().flatten()) {
        fichier.write_all(&valeur.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let (mut poids, mut biais) = initialiser();
    entrainer(&mut poids, &mut biais)?;
    evaluer(&poids, &biais)?;
    enregistrer(&poids, &biais)
}
