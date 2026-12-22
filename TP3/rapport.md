Pour le set up, j'ai mis 42 en RANDOM STATE, cette cosntante sert de point de départ pour les générations des nombres aléatoires

Exercice 1 : 
LoRA va faire une multiplication de matrice de deux matrices plus petites, A et B. 
A est une matrice de compression, donc elle prend en entrée les nombreuses données in_dim et va les rendre de petites tailles, donc rank. 
La matrice B est une matrice de reconstruction, elle prends les informations compressées puis les projette sur la dimension demandée en sortie, out_dim 

Pour initialiser A, on utilise kaiming_uniform_ avec a=math.sqrt(5)
kaming_uniform_ permet de remplir la matrice de nombre aléatoires entre -in_dim et in_dim 
Pour initialiser B, on met la amtrice à zéro, car sinon on injecte du bruit 

Puis dans le forward, on fait le produit matriciel. 

AJOUTER CODE 
