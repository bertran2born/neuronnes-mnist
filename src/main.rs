use std::fs::File;

use std::io::{Read, Seek, SeekFrom};

use std::path::Path;

use std::io;

use std::fs;

use rand::rng;

use rand::Rng;

use std::io::Write;







//[image entrainement, etiquette entrainement, image test, etiquette test] 

const DECALAGE_ENTETE:[usize;4] = [16,8,16,8];

const NB_CHIFFRE:[usize;4] = [60000,60000,10000,10000];

const DIM_IMAGE:usize = 28;

const T_IMAGE:usize = DIM_IMAGE*DIM_IMAGE;



const CERVEAU:[usize;3] = [T_IMAGE,20,10];

const T_CERVEAU:usize = CERVEAU.len();

const T_PANIER:usize = 500;

const NB_PANIER:usize = 100;

const TEST:usize = 0; // 0 si on veut faire l'apprentissage, un entier positif sinon

const NORMALISATION:f64 = 255.;

const INTERVALLE_DEPART:f64 = 5./T_IMAGE as f64;

const COEF_APPRENTISSAGE:f64 = 0.01;





fn lire_chiffre(image:&mut Vec<u8>,etiquette:bool,n:usize,test:bool) -> io::Result<()> {

    let mut fichier;

    let deca;

    let mut t_image = 1;

    if test {

        if etiquette {fichier = File::open("/mnist/etiquette_test")?;deca = DECALAGE_ENTETE[3]}

        else {fichier = File::open("mnist/image_test")?;deca = DECALAGE_ENTETE[2];t_image = T_IMAGE}

    }

    else {

        if etiquette {fichier = File::open("mnist/etiquette_entrainement")?;deca = DECALAGE_ENTETE[1]}

        else {fichier = File::open("mnist/image_entrainement")?;

            deca = DECALAGE_ENTETE[0];t_image = T_IMAGE}

    }

    fichier.seek(SeekFrom::Start((deca+n*t_image) as u64))?;

    fichier.read_exact(image)?;

    Ok(())

}





fn affiche(n:usize,test:bool) {

    let mut image = vec![0;T_IMAGE];

    let _ = lire_chiffre(&mut image,false,n,test);

    

    println!("");

    for i in 0..DIM_IMAGE {

        for j in 0..DIM_IMAGE {

            if image[DIM_IMAGE*i+j] >= 128 {print!("#")}

            else {print!(" ")}

        }

        println!("")

    }

    let _ = lire_chiffre(&mut image,true,n,test);

    println!("Vraie valeur = {}",image[0])

}



fn nom_fichier() -> String {

    let mut nom:String = "".to_string();

    for i in 0..T_CERVEAU {

        nom += &CERVEAU[i].to_string();

        nom += "."

    }

    nom += "bin";

    nom

}



fn enregistrer(poids:&Vec<Vec<f64>>,biais:&Vec<Vec<f64>>) -> io::Result<()> {

    // enregistre les poids suivis des biais

    let mut fichier = File::create(&nom_fichier())?;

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



fn initialise_poids() -> (Vec<Vec<f64>>,Vec<Vec<f64>>) {

    // renvoie les matrices des biais (écrites ligne par ligne) suivi des listes des biais

    let mut poids:Vec<Vec<f64>> = Vec::new();

    let mut biais:Vec<Vec<f64>> = Vec::new();

    if Path::new(&nom_fichier()).exists() {

        let p:Vec<f64>;

        let octets = fs::read(nom_fichier()).expect("");

        p = octets.chunks_exact(8).map(|tranche|{f64::from_le_bytes(tranche.try_into().unwrap())}).collect();

        let mut v;

        let mut deca = 0;

        for i in 0..T_CERVEAU-1 { // récupère les poids

            v = Vec::new();

            for j in 0..CERVEAU[i]*CERVEAU[i+1] {

                v.push(p[deca+j])

            }

            deca += CERVEAU[i]*CERVEAU[i+1];

            poids.push(v)

        }

        for i in 0..T_CERVEAU-1 { // récupère les biais

            v = Vec::new();

            for j in 0..CERVEAU[i+1] {

                v.push(p[deca+j])

            }

            deca += CERVEAU[i+1];

            biais.push(v)

        }

    }

    else {

        let mut generateur = rng();

        let mut v;

        for i in 0..T_CERVEAU-1 { // initialise les poids

            v = Vec::new();

            for _ in 0..CERVEAU[i]*CERVEAU[i+1] {

                v.push(generateur.random_range(-INTERVALLE_DEPART..=INTERVALLE_DEPART))

            }

            poids.push(v)

        }

        for i in 0..T_CERVEAU-1 { // initialise les biais

            v = Vec::new();

            for _ in 0..CERVEAU[i+1] {

                v.push(generateur.random_range(-INTERVALLE_DEPART..=INTERVALLE_DEPART))

            }

            biais.push(v)

        }

    }

    (poids,biais)

}





fn retro_propa(poids:&mut Vec<Vec<f64>>,biais:&mut Vec<Vec<f64>>) {

    let mut dpoids = Vec::new(); // futur gradient pour les poids

    let mut dbiais = Vec::new(); // futur gradient pour les biais

    for i in 0..T_CERVEAU-1 { // intialise les gradients

        dpoids.push(vec![0.;CERVEAU[i]*CERVEAU[i+1]]);

        dbiais.push(vec![0.;CERVEAU[i+1]]);

    }



    // mémorise l'état du reseau pour éviter des calcules redondants 

    let mut reseau = Vec::new();

    let mut reseau_acti = Vec::new();

    let mut dneuronne = Vec::new(); // influence de chaque neuronne sur le résultat final

    for i in 0..CERVEAU.len() {

        reseau.push(vec![0.;CERVEAU[i]]); 

        reseau_acti.push(vec![0.;CERVEAU[i]]);

        dneuronne.push(vec![0.;CERVEAU[i]]) 

    }

    

    let mut image = vec![0;T_IMAGE]; // image que l'on teste

    let mut verite = vec![0]; // ce qu'on est sensé trouver

    let mut veri; // idem en format usize

    let mut generateur = rng();

    let mut id_image; // position de l'image dans la banque de test

    let mut influence_neuro; // influence de chaque neuronne sur le résultat final

    

    println!("");

    for pourcentage in 0..NB_PANIER { // pour chaque panier de test

        println!("Apprentissage = {} %",100*pourcentage/NB_PANIER);

        for _ in 0..T_PANIER { // pour chaque image dans le panier

            id_image = generateur.random_range(0..NB_CHIFFRE[0]);

            let _ = lire_chiffre(&mut image,false,id_image,false);

            let _ = lire_chiffre(&mut verite,true,id_image,false);

            prediction_entrainement(poids,biais,&image,&mut reseau,&mut reseau_acti);

            veri = verite[0] as usize;



            // calcule dneuronne

            for i in 0..CERVEAU[T_CERVEAU-1] {

                if i != veri {dneuronne[T_CERVEAU-1][i] = reseau_acti[T_CERVEAU-1][i]}

                else {dneuronne[T_CERVEAU-1][i] = reseau_acti[T_CERVEAU-1][i]-1.}

            }

            for i in 0..T_CERVEAU-2 { // pour chaque couche

                for j in 0..CERVEAU[T_CERVEAU-2-i] { // pour chaque neuronne dans cette couche

                    influence_neuro = 0.;

                    for k in 0..CERVEAU[T_CERVEAU-1-i] { // on calcule l'importance du neuronne dans le résultat final

                        influence_neuro +=

                    poids[T_CERVEAU-2-i][k*CERVEAU[T_CERVEAU-2-i]+j]*dactivation(reseau[T_CERVEAU-1-i][k])*dneuronne[T_CERVEAU-1-i][k]

                    }

                    dneuronne[T_CERVEAU-2-i][j] = influence_neuro

                }

            }

            // calcule le gradient

            for i in 0..T_CERVEAU-1 {

                for j in 0..CERVEAU[i+1] {

                    dbiais[i][j] += dactivation(reseau[i+1][j])*dneuronne[i+1][j];

                    for k in 0..CERVEAU[i] {

                        dpoids[i][j*CERVEAU[i]+k] += reseau_acti[i][k]*dactivation(reseau[i+1][j])*dneuronne[i+1][j]

                    }

                }

            }

        }

        // met à jour les poids et les biais

        for i in 0..poids.len() {

            for j in 0..poids[i].len() {

                poids[i][j] -= COEF_APPRENTISSAGE*dpoids[i][j]/T_PANIER as f64

            }

        }

        for i in 0..biais.len() {

            for j in 0..biais[i].len() {

                biais[i][j] -= COEF_APPRENTISSAGE*dbiais[i][j]/T_PANIER as f64

            }

        }

        dbiais = dbiais.iter().map(|v| v.iter().map(|_| 0.).collect::<Vec<f64>>()).collect();

        dpoids = dpoids.iter().map(|v| v.iter().map(|_| 0.).collect::<Vec<f64>>()).collect()

    }

    println!("Apprentissage = 100 %");

    println!("")

}





fn max(a:f64,b:f64) -> f64 {

    if a < b {return b}

    a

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





fn prediction_entrainement(poids:&Vec<Vec<f64>>,biais:&Vec<Vec<f64>>,image:&Vec<u8>,

    reseau:&mut Vec<Vec<f64>>,reseau_acti:&mut Vec<Vec<f64>>) {

    // renvoie l'état de tout le réseau pour une image donnée

    for i in 0..image.len() {

        reseau[0][i] = image[i] as f64/NORMALISATION -0.5;

        reseau_acti[0][i] = image[i] as f64/NORMALISATION -0.5

    }

    let mut somme;

    for i in 0..T_CERVEAU-1 { // pour chaque couche

        for j in 0..CERVEAU[i+1] { // pour chaque neuronne calcule les dépendances

            somme = 0.;

            for k in 0..CERVEAU[i] {

                somme += poids[i][j*CERVEAU[i]+k]*reseau_acti[i][k]

            }

            reseau[i+1][j] = somme+biais[i][j];

            reseau_acti[i+1][j] = activation(reseau[i+1][j])

        }

    }

}





fn prediction(poids:&Vec<Vec<f64>>,biais:&Vec<Vec<f64>>,image:&Vec<u8>) -> Vec<f64> {

    // renvoie la probabilité pour chaque neuronne de la sortie que ce soit l'heureux élu

    let mut image64 = Vec::new(); // image (au sens mathématique) de l'image par une couche de neuronnes

    for i in image {image64.push(*i as f64/NORMALISATION -0.5)} // converti l'image en f64

    let mut somme;

    

    for i in 0..T_CERVEAU-1 { // pour chaque couche

        let mut image2:Vec<f64> = vec![0.;CERVEAU[i+1]];

        for j in 0..CERVEAU[i+1] { // pour chaque neuronne calcule les dépendances

            somme = 0.;

            for k in 0..CERVEAU[i] {

                somme += poids[i][j*CERVEAU[i]+k]*image64[k]

            }

            image2[j] = activation(somme+biais[i][j]); // ajout du biais et de la fonction d'activation

        }

        image64 = image2

    }

    image64

}





fn resultat(predic:&Vec<f64>) -> usize {

    // renvoie l'indice du neuronne de la dernière couche qui a le plus grand indice de confiance

    let mut maxi = (0,-1.);

    for i in 0..predic.len() {

        if predic[i] > maxi.1 {maxi = (i,predic[i])}

    }

    return maxi.0

}





fn test(poids:&Vec<Vec<f64>>,biais: &Vec<Vec<f64>>,nb_test:usize) {

    let mut generateur = rng();

    let mut image = vec![0;T_IMAGE]; // image que l'on teste

    let mut verite = vec![0]; // ce qu'on est sensé trouver

    let mut id_image;

    let mut reseau = Vec::new();

    let mut reseau_acti = Vec::new();

    let mut dneuronne = Vec::new(); // influence de chaque neuronne sur le résultat final

    for i in 0..CERVEAU.len() {

        reseau.push(vec![0.;CERVEAU[i]]); 

        reseau_acti.push(vec![0.;CERVEAU[i]]);

        dneuronne.push(vec![0.;CERVEAU[i]]) 

    }

    

    for _ in 0..nb_test {

        id_image = generateur.random_range(0..NB_CHIFFRE[2]);

        let _ = lire_chiffre(&mut image,false,id_image,true);

        let _ = lire_chiffre(&mut verite,true,id_image,true);

        let predic = prediction(poids,biais,&image);

        prediction_entrainement(poids,biais,&image,&mut reseau, &mut reseau_acti);

        

        // println!("{:?}",reseau);

        affiche(id_image,true);

        println!("Valeur prédie = {}",resultat(&predic));

        for i in 0..10 {print!("{} ",i)}

        println!("");

        for i in 0..10 {print!("{} ",predic[i])}

        println!("");

        println!("");

    }

}







fn main() {

    let (mut poids,mut biais) = initialise_poids();

    if TEST != 0 {test(&poids,&biais,TEST)}

    else {retro_propa(&mut poids,&mut biais);test(&poids,&biais,10)}

    let _ = enregistrer(&poids,&biais);

}







