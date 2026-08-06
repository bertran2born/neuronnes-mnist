use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{self, Write};
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

const DIM_IMAGE: usize = 28;
const T_IMAGE: usize = DIM_IMAGE * DIM_IMAGE;
const T_CACHEE: usize = 20;
const T_SORTIE: usize = 10;

const NB_DONNEES_ENTRAINEMENT: usize = 60_000;
const NB_APPRENTISSAGE: usize = 55_000;
const NB_VALIDATION: usize = 5_000;
const NB_TEST: usize = 10_000;

const CHECKPOINTS_EPOQUES: [usize; 7] = [11, 22, 33, 44, 55, 66, 77];

// Laisser false pendant la recherche des hyperparamètres.
// Passer à true une seule fois pour la configuration finalement retenue.
const EVALUER_TEST_FINAL: bool = true;

const T_PANIER: usize = 64;
const NB_EPOQUES: usize = 77;
const NB_LOTS_PAR_EPOQUE: usize = NB_APPRENTISSAGE.div_ceil(T_PANIER);

const GRAINE_INITIALISATION: u64 = 42;
const GRAINE_ECHANTILLONNAGE: u64 = 43;

const FICHIER_IMAGES_ENTRAINEMENT: &str = "mnist/image_entrainement";
const FICHIER_ETIQUETTES_ENTRAINEMENT: &str = "mnist/etiquette_entrainement";
const FICHIER_IMAGES_TEST: &str = "mnist/image_test";
const FICHIER_ETIQUETTES_TEST: &str = "mnist/etiquette_test";
const FICHIER_MODELE: &str = "784.20.10.bin";

#[derive(Debug)]
struct Dataset {
    images: Vec<u8>,
    etiquettes: Vec<u8>,
}

impl Dataset {
    fn charger(
        chemin_images: impl AsRef<Path>,
        chemin_etiquettes: impl AsRef<Path>,
        nombre_attendu: usize,
    ) -> io::Result<Self> {
        let octets_images = fs::read(chemin_images)?;
        let octets_etiquettes = fs::read(chemin_etiquettes)?;

        Self::depuis_idx(&octets_images, &octets_etiquettes, nombre_attendu)
    }

    fn depuis_idx(
        octets_images: &[u8],
        octets_etiquettes: &[u8],
        nombre_attendu: usize,
    ) -> io::Result<Self> {
        let magie_images = lire_u32_be(octets_images, 0, "images")?;
        let nombre_images = lire_u32_be(octets_images, 4, "images")? as usize;
        let lignes = lire_u32_be(octets_images, 8, "images")? as usize;
        let colonnes = lire_u32_be(octets_images, 12, "images")? as usize;

        let magie_etiquettes = lire_u32_be(octets_etiquettes, 0, "etiquettes")?;
        let nombre_etiquettes = lire_u32_be(octets_etiquettes, 4, "etiquettes")? as usize;

        if magie_images != 2051 {
            return donnees_invalides(format!(
                "nombre magique des images invalide: {magie_images}, attendu 2051"
            ));
        }

        if magie_etiquettes != 2049 {
            return donnees_invalides(format!(
                "nombre magique des etiquettes invalide: {magie_etiquettes}, attendu 2049"
            ));
        }

        if nombre_images != nombre_etiquettes {
            return donnees_invalides(format!(
                "{nombre_images} images mais {nombre_etiquettes} etiquettes"
            ));
        }

        if nombre_images != nombre_attendu {
            return donnees_invalides(format!(
                "{nombre_images} exemples, attendu {nombre_attendu}"
            ));
        }

        if (lignes, colonnes) != (DIM_IMAGE, DIM_IMAGE) {
            return donnees_invalides(format!(
                "dimensions {lignes}x{colonnes}, attendu {DIM_IMAGE}x{DIM_IMAGE}"
            ));
        }

        let nombre_pixels = nombre_images
            .checked_mul(T_IMAGE)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "taille IDX excessive"))?;

        let taille_images_attendue = 16_usize
            .checked_add(nombre_pixels)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "taille IDX excessive"))?;

        let taille_etiquettes_attendue = 8_usize
            .checked_add(nombre_etiquettes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "taille IDX excessive"))?;

        if octets_images.len() != taille_images_attendue {
            return donnees_invalides(format!(
                "fichier d'images de {} octets, attendu {taille_images_attendue}",
                octets_images.len()
            ));
        }

        if octets_etiquettes.len() != taille_etiquettes_attendue {
            return donnees_invalides(format!(
                "fichier d'etiquettes de {} octets, attendu {taille_etiquettes_attendue}",
                octets_etiquettes.len()
            ));
        }

        let etiquettes = octets_etiquettes[8..].to_vec();

        if let Some((index, etiquette)) = etiquettes
            .iter()
            .enumerate()
            .find(|(_, etiquette)| **etiquette >= T_SORTIE as u8)
        {
            return donnees_invalides(format!("etiquette {etiquette} invalide a l'indice {index}"));
        }

        Ok(Self {
            images: octets_images[16..].to_vec(),
            etiquettes,
        })
    }

    fn len(&self) -> usize {
        self.etiquettes.len()
    }

    fn image(&self, index: usize) -> &[u8] {
        let debut = index * T_IMAGE;
        &self.images[debut..debut + T_IMAGE]
    }

    fn etiquette(&self, index: usize) -> usize {
        self.etiquettes[index] as usize
    }
}

fn lire_u32_be(octets: &[u8], decalage: usize, type_fichier: &str) -> io::Result<u32> {
    let champ = octets.get(decalage..decalage + 4).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("entete IDX {type_fichier} tronquee"),
        )
    })?;

    Ok(u32::from_be_bytes(
        champ.try_into().expect("le champ contient quatre octets"),
    ))
}

fn donnees_invalides<T>(message: impl Into<String>) -> io::Result<T> {
    Err(io::Error::new(io::ErrorKind::InvalidData, message.into()))
}

struct Reseau {
    poids_entree_cachee: Vec<f64>,
    biais_cachee: Vec<f64>,
    poids_cachee_sortie: Vec<f64>,
    biais_sortie: Vec<f64>,
}

impl Reseau {
    fn xavier(graine: u64) -> Self {
        let mut generateur = StdRng::seed_from_u64(graine);

        let limite_entree_cachee = (6.0 / (T_IMAGE + T_CACHEE) as f64).sqrt();
        let limite_cachee_sortie = (6.0 / (T_CACHEE + T_SORTIE) as f64).sqrt();

        Self {
            poids_entree_cachee: valeurs_aleatoires(
                &mut generateur,
                T_IMAGE * T_CACHEE,
                limite_entree_cachee,
            ),
            biais_cachee: vec![0.0; T_CACHEE],
            poids_cachee_sortie: valeurs_aleatoires(
                &mut generateur,
                T_CACHEE * T_SORTIE,
                limite_cachee_sortie,
            ),
            biais_sortie: vec![0.0; T_SORTIE],
        }
    }

    fn propagation(&self, image: &[u8], cache: &mut CachePropagation) {
        for (entree, pixel) in cache.entree.iter_mut().zip(image) {
            *entree = *pixel as f64 / 255.0 - 0.5;
        }

        for (neurone, ligne_poids) in self.poids_entree_cachee.chunks_exact(T_IMAGE).enumerate() {
            let somme = self.biais_cachee[neurone]
                + ligne_poids
                    .iter()
                    .zip(&cache.entree)
                    .map(|(poids, entree)| poids * entree)
                    .sum::<f64>();

            cache.cachee[neurone] = sigmoid(somme);
        }

        for (classe, ligne_poids) in self.poids_cachee_sortie.chunks_exact(T_CACHEE).enumerate() {
            let somme = self.biais_sortie[classe]
                + ligne_poids
                    .iter()
                    .zip(&cache.cachee)
                    .map(|(poids, activation)| poids * activation)
                    .sum::<f64>();

            cache.sortie[classe] = sigmoid(somme);
        }
    }

    fn accumuler_gradient(&self, image: &[u8], cible: usize, espace: &mut EspaceTravail) {
        self.propagation(image, &mut espace.cache);

        let mut delta_sortie = [0.0; T_SORTIE];

        for (classe, (delta, sortie)) in delta_sortie
            .iter_mut()
            .zip(&espace.cache.sortie)
            .enumerate()
        {
            let valeur_attendue = if classe == cible { 1.0 } else { 0.0 };
            *delta = (sortie - valeur_attendue) * sortie * (1.0 - sortie);

            espace.gradient.biais_sortie[classe] += *delta;

            let debut = classe * T_CACHEE;
            let ligne_gradient = &mut espace.gradient.poids_cachee_sortie[debut..debut + T_CACHEE];

            for (gradient, activation) in ligne_gradient.iter_mut().zip(&espace.cache.cachee) {
                *gradient += *delta * activation;
            }
        }

        for neurone in 0..T_CACHEE {
            let propage = delta_sortie
                .iter()
                .enumerate()
                .map(|(classe, delta)| {
                    self.poids_cachee_sortie[classe * T_CACHEE + neurone] * delta
                })
                .sum::<f64>();

            let activation = espace.cache.cachee[neurone];
            let delta_cachee = propage * activation * (1.0 - activation);

            espace.gradient.biais_cachee[neurone] += delta_cachee;

            let debut = neurone * T_IMAGE;
            let ligne_gradient = &mut espace.gradient.poids_entree_cachee[debut..debut + T_IMAGE];

            for (gradient, entree) in ligne_gradient.iter_mut().zip(&espace.cache.entree) {
                *gradient += delta_cachee * entree;
            }
        }
    }

    fn appliquer_gradient(&mut self, gradient: &Gradient, taille_panier: usize, taux: f64) {
        let facteur = taux / taille_panier as f64;

        soustraire_gradient(
            &mut self.poids_entree_cachee,
            &gradient.poids_entree_cachee,
            facteur,
        );
        soustraire_gradient(&mut self.biais_cachee, &gradient.biais_cachee, facteur);
        soustraire_gradient(
            &mut self.poids_cachee_sortie,
            &gradient.poids_cachee_sortie,
            facteur,
        );
        soustraire_gradient(&mut self.biais_sortie, &gradient.biais_sortie, facteur);
    }

    fn enregistrer(&self, chemin: impl AsRef<Path>) -> io::Result<()> {
        let mut fichier = File::create(chemin)?;

        for valeur in self
            .poids_entree_cachee
            .iter()
            .chain(&self.poids_cachee_sortie)
            .chain(&self.biais_cachee)
            .chain(&self.biais_sortie)
        {
            fichier.write_all(&valeur.to_le_bytes())?;
        }

        fichier.flush()
    }
}

fn valeurs_aleatoires(generateur: &mut StdRng, nombre: usize, limite: f64) -> Vec<f64> {
    (0..nombre)
        .map(|_| generateur.random_range(-limite..=limite))
        .collect()
}

fn sigmoid(valeur: f64) -> f64 {
    if valeur >= 0.0 {
        1.0 / (1.0 + (-valeur).exp())
    } else {
        let exponentielle = valeur.exp();
        exponentielle / (1.0 + exponentielle)
    }
}

fn taux_apprentissage(epoque: usize) -> f64 {
    if epoque < 11 {
        0.5
    } else if epoque < 22 {
        0.2
    } else if epoque < 33 {
        0.1
    } else if epoque < 44 {
        0.05
    } else if epoque < 55 {
        0.02
    } else if epoque < 66 {
        0.01
    } else {
        0.005
    }
}

fn soustraire_gradient(parametres: &mut [f64], gradient: &[f64], facteur: f64) {
    for (parametre, derivee) in parametres.iter_mut().zip(gradient) {
        *parametre -= facteur * derivee;
    }
}

struct CachePropagation {
    entree: Vec<f64>,
    cachee: Vec<f64>,
    sortie: Vec<f64>,
}

impl CachePropagation {
    fn nouveau() -> Self {
        Self {
            entree: vec![0.0; T_IMAGE],
            cachee: vec![0.0; T_CACHEE],
            sortie: vec![0.0; T_SORTIE],
        }
    }
}

struct Gradient {
    poids_entree_cachee: Vec<f64>,
    biais_cachee: Vec<f64>,
    poids_cachee_sortie: Vec<f64>,
    biais_sortie: Vec<f64>,
}

impl Gradient {
    fn nouveau() -> Self {
        Self {
            poids_entree_cachee: vec![0.0; T_IMAGE * T_CACHEE],
            biais_cachee: vec![0.0; T_CACHEE],
            poids_cachee_sortie: vec![0.0; T_CACHEE * T_SORTIE],
            biais_sortie: vec![0.0; T_SORTIE],
        }
    }

    fn mettre_a_zero(&mut self) {
        self.poids_entree_cachee.fill(0.0);
        self.biais_cachee.fill(0.0);
        self.poids_cachee_sortie.fill(0.0);
        self.biais_sortie.fill(0.0);
    }

    fn ajouter(&mut self, autre: &Self) {
        ajouter_vecteurs(&mut self.poids_entree_cachee, &autre.poids_entree_cachee);
        ajouter_vecteurs(&mut self.biais_cachee, &autre.biais_cachee);
        ajouter_vecteurs(&mut self.poids_cachee_sortie, &autre.poids_cachee_sortie);
        ajouter_vecteurs(&mut self.biais_sortie, &autre.biais_sortie);
    }
}

fn ajouter_vecteurs(destination: &mut [f64], source: &[f64]) {
    for (destination, source) in destination.iter_mut().zip(source) {
        *destination += source;
    }
}

struct EspaceTravail {
    cache: CachePropagation,
    gradient: Gradient,
}

impl EspaceTravail {
    fn nouveau() -> Self {
        Self {
            cache: CachePropagation::nouveau(),
            gradient: Gradient::nouveau(),
        }
    }
}

fn entrainer(reseau: &mut Reseau, donnees: &Dataset) {
    assert_eq!(donnees.len(), NB_DONNEES_ENTRAINEMENT);

    let nombre_threads = rayon::current_num_threads().clamp(1, T_PANIER);
    let mut espaces = (0..nombre_threads)
        .map(|_| EspaceTravail::nouveau())
        .collect::<Vec<_>>();

    let mut gradient_total = Gradient::nouveau();
    let mut indices = (0..NB_APPRENTISSAGE).collect::<Vec<_>>();
    let mut generateur = StdRng::seed_from_u64(GRAINE_ECHANTILLONNAGE);

    println!(
        "entrainement | architecture {T_IMAGE} -> {T_CACHEE} -> {T_SORTIE} | \
sigmoid + MSE | Xavier | lots {T_PANIER} | epoques {NB_EPOQUES} | \
{NB_LOTS_PAR_EPOQUE} lots/epoque | lr 0.5 -> 0.2 -> 0.1 -> 0.05 -> 0.02 | \
threads {nombre_threads}"
    );

    for epoque in 0..NB_EPOQUES {
        indices.shuffle(&mut generateur);

        let taux = taux_apprentissage(epoque);
        let numero_epoque = epoque + 1;

        if matches!(numero_epoque, 1 | 12 | 23 | 34 | 45) {
            println!("taux d'apprentissage = {taux}");
        }

        for panier in indices.chunks(T_PANIER) {
            let nombre_espaces = espaces.len();
            let reseau_lecture: &Reseau = reseau;

            espaces
                .par_iter_mut()
                .enumerate()
                .for_each(|(numero_espace, espace)| {
                    espace.gradient.mettre_a_zero();

                    let debut = numero_espace * panier.len() / nombre_espaces;
                    let fin = (numero_espace + 1) * panier.len() / nombre_espaces;

                    for &index in &panier[debut..fin] {
                        reseau_lecture.accumuler_gradient(
                            donnees.image(index),
                            donnees.etiquette(index),
                            espace,
                        );
                    }
                });

            gradient_total.mettre_a_zero();

            for espace in &espaces {
                gradient_total.ajouter(&espace.gradient);
            }

            reseau.appliquer_gradient(&gradient_total, panier.len(), taux);
        }

        let pourcentage = 100 * numero_epoque / NB_EPOQUES;
        println!(
            "epoque {numero_epoque:>2}/{NB_EPOQUES} | \
apprentissage {pourcentage:>3}% | taux {taux}"
        );

        if CHECKPOINTS_EPOQUES.contains(&numero_epoque) {
            let apprentissage = evaluer(
                reseau,
                donnees,
                0..NB_APPRENTISSAGE,
            );

            apprentissage.afficher("apprentissage");

            let validation = evaluer(
                reseau,
                donnees,
                NB_APPRENTISSAGE..NB_DONNEES_ENTRAINEMENT,
            );

            validation.afficher("validation");
        }
    }
}

fn classe_predite(sorties: &[f64]) -> usize {
    sorties
        .iter()
        .enumerate()
        .max_by(|gauche, droite| gauche.1.total_cmp(droite.1))
        .map_or(0, |(classe, _)| classe)
}

fn erreur_quadratique(sorties: &[f64], cible: usize) -> f64 {
    0.5 * sorties
        .iter()
        .enumerate()
        .map(|(classe, sortie)| {
            let valeur_attendue = if classe == cible { 1.0 } else { 0.0 };
            (sortie - valeur_attendue).powi(2)
        })
        .sum::<f64>()
}

#[derive(Clone, Copy)]
struct Metriques {
    perte: f64,
    correctes: usize,
    nombre: usize,
}

impl Metriques {
    fn exactitude(self) -> f64 {
        self.correctes as f64 / self.nombre as f64
    }

    fn afficher(self, nom: &str) {
        println!(
            "{nom} | perte {:.6} | exactitude {:.2}% | {}/{}",
            self.perte,
            100.0 * self.exactitude(),
            self.correctes,
            self.nombre,
        );
    }
}

fn evaluer(reseau: &Reseau, donnees: &Dataset, intervalle: Range<usize>) -> Metriques {
    let nombre = intervalle.end - intervalle.start;

    let (perte_totale, correctes) = intervalle
        .into_par_iter()
        .map_init(CachePropagation::nouveau, |cache, index| {
            reseau.propagation(donnees.image(index), cache);

            let cible = donnees.etiquette(index);
            let perte = erreur_quadratique(&cache.sortie, cible);
            let correcte = usize::from(classe_predite(&cache.sortie) == cible);

            (perte, correcte)
        })
        .reduce(
            || (0.0, 0),
            |gauche, droite| (gauche.0 + droite.0, gauche.1 + droite.1),
        );

    Metriques {
        perte: perte_totale / nombre as f64,
        correctes,
        nombre,
    }
}

fn main() -> io::Result<()> {
    let debut_total = Instant::now();

    assert_eq!(NB_APPRENTISSAGE + NB_VALIDATION, NB_DONNEES_ENTRAINEMENT);

    // Chargement des 60 000 images :
    // - 55 000 pour l'apprentissage ;
    // - 5 000 pour la validation.
    let debut_chargement = Instant::now();

    let entrainement = Dataset::charger(
        FICHIER_IMAGES_ENTRAINEMENT,
        FICHIER_ETIQUETTES_ENTRAINEMENT,
        NB_DONNEES_ENTRAINEMENT,
    )?;

    println!(
        "MNIST d'apprentissage chargé et validé en {:.3}s",
        debut_chargement.elapsed().as_secs_f64()
    );

    // Création et entraînement du réseau.
    let mut reseau = Reseau::xavier(GRAINE_INITIALISATION);

    let debut_entrainement = Instant::now();

    entrainer(&mut reseau, &entrainement);

    println!(
        "entraînement terminé en {:.3}s",
        debut_entrainement.elapsed().as_secs_f64()
    );

    // Le test n'est évalué que pour la configuration finale.
    if EVALUER_TEST_FINAL {
        let debut_test = Instant::now();

        let test = Dataset::charger(FICHIER_IMAGES_TEST, FICHIER_ETIQUETTES_TEST, NB_TEST)?;

        let metriques_test = evaluer(&reseau, &test, 0..NB_TEST);
        metriques_test.afficher("test");

        println!("test terminé en {:.3}s", debut_test.elapsed().as_secs_f64());
    } else {
        println!(
            "jeu de test réservé : \
             mettre EVALUER_TEST_FINAL à true uniquement \
             pour la configuration retenue"
        );
    }

    reseau.enregistrer(FICHIER_MODELE)?;
    println!("modèle enregistré dans {FICHIER_MODELE}");

    println!("durée totale {:.3}s", debut_total.elapsed().as_secs_f64());

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_reste_finie_pour_des_valeurs_extremes() {
        for valeur in [-1_000.0, -10.0, 0.0, 10.0, 1_000.0] {
            let sortie = sigmoid(valeur);
            assert!(sortie.is_finite());
            assert!((0.0..=1.0).contains(&sortie));
        }
    }

    #[test]
    fn xavier_produit_les_bonnes_dimensions() {
        let reseau = Reseau::xavier(42);

        assert_eq!(reseau.poids_entree_cachee.len(), T_IMAGE * T_CACHEE);
        assert_eq!(reseau.biais_cachee.len(), T_CACHEE);
        assert_eq!(reseau.poids_cachee_sortie.len(), T_CACHEE * T_SORTIE);
        assert_eq!(reseau.biais_sortie.len(), T_SORTIE);
    }

    #[test]
    fn erreur_quadratique_est_nulle_pour_la_cible_parfaite() {
        let mut sorties = [0.0; T_SORTIE];
        sorties[4] = 1.0;

        assert_eq!(erreur_quadratique(&sorties, 4), 0.0);
    }

    #[test]
    fn taux_apprentissage_diminue_aux_bonnes_epoques() {
        assert_eq!(taux_apprentissage(0), 0.5);
        assert_eq!(taux_apprentissage(10), 0.5);
        assert_eq!(taux_apprentissage(11), 0.2);
        assert_eq!(taux_apprentissage(21), 0.2);
        assert_eq!(taux_apprentissage(22), 0.1);
        assert_eq!(taux_apprentissage(32), 0.1);
        assert_eq!(taux_apprentissage(33), 0.05);
        assert_eq!(taux_apprentissage(43), 0.05);
        assert_eq!(taux_apprentissage(44), 0.02);
        assert_eq!(taux_apprentissage(NB_EPOQUES - 1), 0.02);
    }

    #[test]
    fn somme_des_gradients_locaux_egale_gradient_sequentiel() {
        let reseau = Reseau::xavier(42);
        let image_noire = vec![0_u8; T_IMAGE];
        let image_blanche = vec![255_u8; T_IMAGE];

        let mut sequentiel = EspaceTravail::nouveau();
        reseau.accumuler_gradient(&image_noire, 2, &mut sequentiel);
        reseau.accumuler_gradient(&image_blanche, 7, &mut sequentiel);

        let mut local_a = EspaceTravail::nouveau();
        let mut local_b = EspaceTravail::nouveau();
        reseau.accumuler_gradient(&image_noire, 2, &mut local_a);
        reseau.accumuler_gradient(&image_blanche, 7, &mut local_b);
        local_a.gradient.ajouter(&local_b.gradient);

        for (attendu, obtenu) in sequentiel
            .gradient
            .poids_entree_cachee
            .iter()
            .zip(&local_a.gradient.poids_entree_cachee)
            .chain(
                sequentiel
                    .gradient
                    .biais_cachee
                    .iter()
                    .zip(&local_a.gradient.biais_cachee),
            )
            .chain(
                sequentiel
                    .gradient
                    .poids_cachee_sortie
                    .iter()
                    .zip(&local_a.gradient.poids_cachee_sortie),
            )
            .chain(
                sequentiel
                    .gradient
                    .biais_sortie
                    .iter()
                    .zip(&local_a.gradient.biais_sortie),
            )
        {
            assert!((attendu - obtenu).abs() < 1e-12);
        }
    }
}