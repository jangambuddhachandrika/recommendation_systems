"""
Seed script: populates the database with sample users, items, and interactions
so the recommendation models have data to train on immediately.
"""
import asyncio
import random
from datetime import datetime, timedelta
from uuid import uuid4

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.models.orm_models import Base, User, Item, Interaction, Rating, ItemCategory, InteractionType
from shared.utils.auth import hash_password

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+asyncpg://recuser:recpass@localhost:5432/recdb")

engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

MOVIES = [
    ("Interstellar", ["sci-fi", "space", "time-travel"], {"director": "Nolan", "year": 2014}),
    ("Arrival", ["sci-fi", "linguistics", "aliens"], {"director": "Villeneuve", "year": 2016}),
    ("Gravity", ["sci-fi", "space", "survival"], {"director": "Cuarón", "year": 2013}),
    ("The Martian", ["sci-fi", "space", "survival"], {"director": "Scott", "year": 2015}),
    ("Inception", ["sci-fi", "thriller", "dreams"], {"director": "Nolan", "year": 2010}),
    ("The Dark Knight", ["action", "thriller", "superhero"], {"director": "Nolan", "year": 2008}),
    ("Parasite", ["drama", "thriller", "korean"], {"director": "Bong", "year": 2019}),
    ("1917", ["war", "drama", "historical"], {"director": "Mendes", "year": 2019}),
    ("Whiplash", ["drama", "music", "ambition"], {"director": "Chazelle", "year": 2014}),
    ("Her", ["sci-fi", "romance", "AI"], {"director": "Jonze", "year": 2013}),
    ("Ex Machina", ["sci-fi", "AI", "thriller"], {"director": "Garland", "year": 2014}),
    ("Blade Runner 2049", ["sci-fi", "neo-noir", "dystopia"], {"director": "Villeneuve", "year": 2017}),
    ("Mad Max: Fury Road", ["action", "post-apocalyptic", "dystopia"], {"director": "Miller", "year": 2015}),
    ("La La Land", ["romance", "music", "drama"], {"director": "Chazelle", "year": 2016}),
    ("Dunkirk", ["war", "historical", "thriller"], {"director": "Nolan", "year": 2017}),
    ("Joker", ["drama", "thriller", "psychological"], {"director": "Phillips", "year": 2019}),
    ("Avengers: Endgame", ["action", "superhero", "sci-fi"], {"director": "Russo", "year": 2019}),
    ("Get Out", ["horror", "thriller", "social"], {"director": "Peele", "year": 2017}),
    ("Hereditary", ["horror", "psychological", "family"], {"director": "Aster", "year": 2018}),
    ("Midsommar", ["horror", "folk", "psychological"], {"director": "Aster", "year": 2019}),
]

INTERESTS_POOL = [
    ["sci-fi", "space", "technology"],
    ["drama", "art-house", "foreign"],
    ["thriller", "mystery", "crime"],
    ["action", "superhero", "blockbuster"],
    ["horror", "psychological", "suspense"],
    ["romance", "comedy", "feel-good"],
]

LOCATIONS = ["New York", "London", "Tokyo", "Berlin", "Sydney", "Toronto", "Paris", "Seoul"]


async def seed():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as db:
        print("Seeding users...")
        users = []
        for i in range(50):
            user = User(
                id=uuid4(),
                username=f"user_{i:03d}",
                email=f"user_{i:03d}@example.com",
                hashed_password=hash_password("password123"),
                age=random.randint(18, 65),
                location=random.choice(LOCATIONS),
                interests=random.choice(INTERESTS_POOL),
                skills=["python", "data-analysis"] if i % 5 == 0 else [],
                preferences={"preferred_language": random.choice(["en", "fr", "de", "ja"])},
            )
            db.add(user)
            users.append(user)
        await db.commit()
        print(f"  Created {len(users)} users")

        print("Seeding items...")
        items = []
        for title, tags, meta in MOVIES:
            item = Item(
                id=uuid4(),
                title=title,
                category=ItemCategory.MOVIE,
                description=f"A critically acclaimed film about {', '.join(tags[:2])}.",
                tags=tags,
                metadata_=meta,
                view_count=random.randint(100, 10000),
                like_count=random.randint(10, 1000),
                purchase_count=random.randint(0, 200),
                created_at=datetime.utcnow() - timedelta(days=random.randint(30, 730)),
            )
            db.add(item)
            items.append(item)
        await db.commit()
        print(f"  Created {len(items)} items")

        print("Seeding interactions...")
        interaction_types = list(InteractionType)
        interaction_count = 0
        for user in users:
            num_interactions = random.randint(5, 30)
            viewed_items = random.sample(items, min(num_interactions, len(items)))
            for item in viewed_items:
                inter_type = random.choice([
                    InteractionType.VIEW, InteractionType.VIEW,
                    InteractionType.CLICK, InteractionType.LIKE,
                    InteractionType.WATCH, InteractionType.PURCHASE,
                ])
                interaction = Interaction(
                    id=uuid4(),
                    user_id=user.id,
                    item_id=item.id,
                    interaction_type=inter_type,
                    watch_duration_seconds=random.uniform(300, 7200) if inter_type == InteractionType.WATCH else None,
                    completion_percentage=random.uniform(10, 100) if inter_type == InteractionType.WATCH else None,
                    session_id=str(uuid4()),
                    timestamp=datetime.utcnow() - timedelta(
                        days=random.randint(0, 90),
                        hours=random.randint(0, 23),
                    ),
                )
                db.add(interaction)
                interaction_count += 1
        await db.commit()
        print(f"  Created {interaction_count} interactions")

        print("Seeding ratings...")
        rating_count = 0
        for user in users:
            rated_items = random.sample(items, random.randint(2, 8))
            for item in rated_items:
                rating = Rating(
                    id=uuid4(),
                    user_id=user.id,
                    item_id=item.id,
                    rating=round(random.uniform(1, 5), 1),
                )
                db.add(rating)
                rating_count += 1
        await db.commit()
        print(f"  Created {rating_count} ratings")

    print("\nSeed complete!")
    print(f"  Users: {len(users)}")
    print(f"  Items: {len(items)}")
    print(f"  Interactions: {interaction_count}")
    print(f"  Ratings: {rating_count}")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(seed())
