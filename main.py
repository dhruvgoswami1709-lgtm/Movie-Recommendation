# ==========================
# 🎬 MOVIE RECOMMENDER APP
# ==========================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------------------------------------
# 1️⃣ SAMPLE DATA (embedded, 55 movies)
# -------------------------------------------------------------
data = {
    'title': [
        'The Dark Knight', 'Inception', 'Interstellar', 'The Prestige', 'Memento', 'Dunkirk',
        'The Godfather', 'The Godfather: Part II', 'The Godfather: Part III', 'Scarface', 'Donnie Brasco', 'Apocalypse Now',
        'The Matrix', 'The Matrix Reloaded', 'The Matrix Revolutions', 'John Wick', 'John Wick: Chapter 2', 'John Wick: Chapter 3',
        'Avengers: Endgame', 'Avengers: Infinity War', 'Iron Man', 'Captain America: The Winter Soldier', 'Thor: Ragnarok', 'Black Panther',
        'The Shawshank Redemption', 'The Green Mile', 'Forrest Gump', 'Fight Club', 'Se7en', 'Gone Girl',
        'Jurassic Park', 'Jurassic World', 'Jurassic Park: The Lost World', 'The Lion King', 'Aladdin', 'Beauty and the Beast',
        'Toy Story', 'Toy Story 2', 'Toy Story 3', 'Finding Nemo', 'Finding Dory', 'Inside Out',
        'Harry Potter and the Sorcerer\'s Stone', 'Harry Potter and the Chamber of Secrets', 'Harry Potter and the Prisoner of Azkaban',
        'The Hunger Games', 'Catching Fire', 'Mockingjay Part 1', 'Mockingjay Part 2',
        'Pirates of the Caribbean: The Curse of the Black Pearl', 'Dead Man\'s Chest', 'At World\'s End', 'On Stranger Tides',
        'Guardians of the Galaxy', 'Guardians of the Galaxy Vol. 2', 'Doctor Strange', 'Spider-Man: Homecoming'
    ],
    'cast': [
        ['Christian Bale','Heath Ledger','Aaron Eckhart'], ['Leonardo DiCaprio','Joseph Gordon-Levitt','Elliot Page'], ['Matthew McConaughey','Anne Hathaway','Jessica Chastain'],
        ['Hugh Jackman','Christian Bale','Scarlett Johansson'], ['Guy Pearce','Carrie-Anne Moss','Joe Pantoliano'], ['Fionn Whitehead','Tom Hardy','Mark Rylance'],
        ['Marlon Brando','Al Pacino','James Caan'], ['Al Pacino','Robert De Niro','Robert Duvall'], ['Al Pacino','Diane Keaton','Talia Shire'],
        ['Al Pacino','Michelle Pfeiffer','Steven Bauer'], ['Al Pacino','Johnny Depp','Michael Madsen'], ['Martin Sheen','Marlon Brando','Robert Duvall'],
        ['Keanu Reeves','Laurence Fishburne','Carrie-Anne Moss'], ['Keanu Reeves','Carrie-Anne Moss','Hugo Weaving'], ['Keanu Reeves','Carrie-Anne Moss','Hugo Weaving'],
        ['Keanu Reeves','Ian McShane','Halle Berry'], ['Keanu Reeves','Ian McShane','Ruby Rose'], ['Keanu Reeves','Halle Berry','Laurence Fishburne'],
        ['Robert Downey Jr.','Chris Evans','Mark Ruffalo'], ['Robert Downey Jr.','Chris Hemsworth','Scarlett Johansson'], ['Robert Downey Jr.','Gwyneth Paltrow','Jeff Bridges'],
        ['Chris Evans','Scarlett Johansson','Sebastian Stan'], ['Chris Hemsworth','Tom Hiddleston','Cate Blanchett'], ['Chadwick Boseman','Michael B. Jordan','Lupita Nyong\'o'],
        ['Tim Robbins','Morgan Freeman','Bob Gunton'], ['Tom Hanks','Michael Clarke Duncan','David Morse'], ['Tom Hanks','Robin Wright','Gary Sinise'],
        ['Brad Pitt','Edward Norton','Helena Bonham Carter'], ['Brad Pitt','Morgan Freeman','Kevin Spacey'], ['Ben Affleck','Rosamund Pike','Neil Patrick Harris'],
        ['Sam Neill','Laura Dern','Jeff Goldblum'], ['Chris Pratt','Bryce Dallas Howard','Vincent D\'Onofrio'], ['Jeff Goldblum','Julianne Moore','Arliss Howard'],
        ['Matthew Broderick','Jeremy Irons','James Earl Jones'], ['Mena Massoud','Will Smith','Naomi Scott'], ['Emma Watson','Dan Stevens','Luke Evans'],
        ['Tom Hanks','Tim Allen','Don Rickles'], ['Tom Hanks','Tim Allen','Joan Cusack'], ['Tom Hanks','Tim Allen','Joan Cusack'],
        ['Albert Brooks','Ellen DeGeneres','Alexander Gould'], ['Ellen DeGeneres','Albert Brooks','Dory'], ['Amy Poehler','Phyllis Smith','Richard Kind'],
        ['Daniel Radcliffe','Emma Watson','Rupert Grint'], ['Daniel Radcliffe','Emma Watson','Rupert Grint'], ['Daniel Radcliffe','Emma Watson','Rupert Grint'],
        ['Jennifer Lawrence','Josh Hutcherson','Liam Hemsworth'], ['Jennifer Lawrence','Josh Hutcherson','Liam Hemsworth'], ['Jennifer Lawrence','Josh Hutcherson','Liam Hemsworth'], ['Jennifer Lawrence','Josh Hutcherson','Liam Hemsworth'],
        ['Johnny Depp','Orlando Bloom','Keira Knightley'], ['Johnny Depp','Orlando Bloom','Keira Knightley'], ['Johnny Depp','Orlando Bloom','Keira Knightley'], ['Johnny Depp','Geoffrey Rush','Penélope Cruz'],
        ['Chris Pratt','Zoe Saldana','Dave Bautista'], ['Chris Pratt','Zoe Saldana','Dave Bautista'], ['Benedict Cumberbatch','Chiwetel Ejiofor','Rachel McAdams'], ['Tom Holland','Michael Keaton','Robert Downey Jr.']
    ],
    'genres': [
        ['Action','Crime','Drama'], ['Action','Adventure','Sci-Fi'], ['Adventure','Drama','Sci-Fi'], ['Drama','Mystery','Sci-Fi'], ['Mystery','Thriller'], ['Action','Drama','History'],
        ['Crime','Drama'], ['Crime','Drama'], ['Crime','Drama'], ['Crime','Drama'], ['Crime','Drama'], ['Drama','War'],
        ['Action','Sci-Fi'], ['Action','Sci-Fi'], ['Action','Sci-Fi'], ['Action','Thriller'], ['Action','Thriller'], ['Action','Thriller'],
        ['Action','Adventure','Sci-Fi'], ['Action','Adventure','Sci-Fi'], ['Action','Sci-Fi'], ['Action','Adventure','Thriller'], ['Action','Adventure','Comedy'], ['Action','Adventure','Sci-Fi'],
        ['Drama','Crime'], ['Drama','Crime'], ['Drama','Romance'], ['Drama','Thriller'], ['Crime','Thriller'], ['Mystery','Thriller'],
        ['Adventure','Sci-Fi'], ['Adventure','Action','Sci-Fi'], ['Adventure','Sci-Fi'], ['Animation','Adventure','Drama'], ['Animation','Adventure','Comedy'], ['Animation','Family','Romance'],
        ['Animation','Adventure','Comedy'], ['Animation','Adventure','Comedy'], ['Animation','Adventure','Comedy'], ['Animation','Adventure','Comedy'], ['Animation','Adventure','Comedy'], ['Animation','Adventure','Comedy'],
        ['Adventure','Fantasy'], ['Adventure','Fantasy'], ['Adventure','Fantasy'], ['Action','Adventure','Sci-Fi'], ['Action','Adventure','Sci-Fi'], ['Action','Adventure','Sci-Fi'], ['Action','Adventure','Sci-Fi'],
        ['Action','Adventure','Fantasy'], ['Action','Adventure','Fantasy'], ['Action','Adventure','Fantasy'], ['Action','Adventure','Fantasy'],
        ['Action','Adventure','Sci-Fi'], ['Action','Adventure','Sci-Fi'], ['Action','Adventure','Sci-Fi'], ['Action','Adventure','Sci-Fi']
    ],
    'keywords': [
        ['hero','villain','chaos'], ['dream','subconscious','heist'], ['space','time','future'], ['magic','rivalry','illusion'], ['memory','revenge','detective'], ['war','evacuation','survival'],
        ['mafia','family','crime'], ['mafia','family','revenge'], ['mafia','family','legacy'], ['gangster','violence','crime'], ['undercover','gangster','crime'], ['war','vietnam','army'],
        ['virtual','reality','ai'], ['virtual','reality','matrix'], ['virtual','reality','agents'], ['assassin','revenge','guns'], ['assassin','guns','mafia'], ['assassin','dogs','guns'],
        ['superhero','avengers','time'], ['superhero','infinity','stones'], ['armor','technology','hero'], ['super soldier','spy','winter'], ['hammers','asgard','fight'], ['vibranium','king','wakanda'],
        ['prison','friendship','hope'], ['death row','miracle','faith'], ['life','journey','love'], ['fight','anarchy','identity'], ['crime','detective','mystery'], ['missing','wife','crime'],
        ['dinosaurs','park','science'], ['dinosaurs','theme','park'], ['dinosaurs','danger','rescue'], ['lion','pride','king'], ['magic','lamp','genie'], ['curse','beast','love'],
        ['toys','friendship','adventure'], ['toys','rescue','friendship'], ['toys','rescue','adventure'], ['ocean','search','fish'], ['ocean','search','family'], ['emotions','mind','child'],
        ['magic','wizard','school'], ['magic','wizard','chamber'], ['magic','wizard','prison'], ['dystopia','rebellion','archery'], ['rebellion','district','games'], ['rebellion','rescue','freedom'], ['rebellion','fight','freedom'],
        ['pirates','treasure','ship'], ['pirates','treasure','cursed'], ['pirates','battle','ship'], ['pirates','search','voyage'],
        ['guardians','galaxy','space'], ['guardians','galaxy','music'], ['magic','sorcery','time'], ['spiderman','highschool','hero']
    ],
    'director': [
        'Christopher Nolan','Christopher Nolan','Christopher Nolan','Christopher Nolan','Christopher Nolan','Christopher Nolan',
        'Francis Ford Coppola','Francis Ford Coppola','Francis Ford Coppola','Brian De Palma','Mike Newell','Francis Ford Coppola',
        'Lana Wachowski','Lana Wachowski','Lana Wachowski','Chad Stahelski','Chad Stahelski','Chad Stahelski',
        'Anthony Russo','Anthony Russo','Jon Favreau','Anthony Russo','Taika Waititi','Ryan Coogler',
        'Frank Darabont','Frank Darabont','Robert Zemeckis','David Fincher','David Fincher','David Fincher',
        'Steven Spielberg','Colin Trevorrow','Steven Spielberg','Roger Allers','Guy Ritchie','Bill Condon',
        'John Lasseter','John Lasseter','Lee Unkrich','Andrew Stanton','Andrew Stanton','Pete Docter',
        'Chris Columbus','Chris Columbus','Alfonso Cuarón','Gary Ross','Francis Lawrence','Francis Lawrence','Francis Lawrence',
        'Gore Verbinski','Gore Verbinski','Gore Verbinski','Rob Marshall','James Gunn','James Gunn','Scott Derrickson','Jon Watts'
    ]
}

df = pd.DataFrame(data)

# -------------------------------------------------------------
# 2️⃣ CLEAN & PREPARE DATA
# -------------------------------------------------------------
def clean_data(x):
    if isinstance(x, list):
        return [str.lower(i.replace(" ", "")) for i in x]
    elif isinstance(x, str):
        return str.lower(x.replace(" ", ""))
    else:
        return ''

for feature in ['cast','genres','keywords','director']:
    df[feature] = df[feature].apply(clean_data)

def create_soup(x):
    return ' '.join(x['keywords']) + ' ' + ' '.join(x['cast']) + ' ' + x['director'] + ' ' + ' '.join(x['genres'])

df['soup'] = df.apply(create_soup, axis=1)

# -------------------------------------------------------------
# 3️⃣ CREATE SIMILARITY MATRIX
# -------------------------------------------------------------
@st.cache_resource
def build_similarity():
    count = CountVectorizer(stop_words='english')
    count_matrix = count.fit_transform(df['soup'])
    cosine_sim = cosine_similarity(count_matrix, count_matrix)
    return cosine_sim

cosine_sim = build_similarity()

# reverse map of movie titles
indices = pd.Series(df.index, index=df['title']).drop_duplicates()

# -------------------------------------------------------------
# 4️⃣ RECOMMENDATION FUNCTION
# -------------------------------------------------------------
def get_recommendations(title, cosine_sim=cosine_sim):
    if title not in indices:
        return pd.Series(["Movie not found in dataset."])
    
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]  # top 10
    movie_indices = [i[0] for i in sim_scores]
    
    return pd.Series(df['title'].iloc[movie_indices].values, index=df.index[movie_indices])

# -------------------------------------------------------------
# 5️⃣ STREAMLIT UI
# -------------------------------------------------------------
st.title("🎥 Movie Recommendation System")
st.markdown("Select a movie and get top 10 similar movies based on content!")

movie_list = df['title'].values
selected_movie = st.selectbox("Choose a movie:", movie_list)

if st.button("Recommend"):
    recommendations = get_recommendations(selected_movie)
    st.subheader("Recommended Movies:")
    st.write(recommendations)


