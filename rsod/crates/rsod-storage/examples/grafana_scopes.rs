//! Read-only probe for tests/load.integration.spec.ts on a disposable DB.
//! Return only identities of nonempty K-means archives, never model contents.
use postgres::{Client, NoTls};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut db = Client::connect(&std::env::var("RSOD_TEST_PG_B")?, NoTls)?;
    let exists: bool = db
        .query_one("SELECT to_regclass('models') IS NOT NULL", &[])?
        .get(0);
    if exists {
        let query = "SELECT uuid FROM models
                     WHERE uuid LIKE 'v2:%:kmeans:v3:%' AND octet_length(artifacts)>0
                     ORDER BY uuid";
        for row in db.query(query, &[])? {
            println!("{}", row.get::<_, String>(0));
        }
    }
    Ok(())
}
