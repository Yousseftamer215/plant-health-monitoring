
use plant_health_db_full;

// CRUD examples

db.users.insertOne({
  name: "Test User",
  email: "test@example.com",
  password_hash: "hashed-password",
  created_at: new Date()
});

db.users.find({ email: "test@example.com" });

db.users.updateOne(
  { email: "test@example.com" },
  { $set: { name: "Updated User" } }
);

db.users.deleteOne({ email: "test@example.com" });

// Indexes

db.users.createIndex({ email: 1 }, { unique: true });
db.predictions.createIndex({ user_id: 1, created_at: -1 });

db.users.find({ email: "test@example.com" }).explain("executionStats");

// Aggregation: average Soil_Moisture by Plant_Health_Status

db.dataset.aggregate([
  { $group: { _id: "$Plant_Health_Status", avgMoisture: { $avg: "$Soil_Moisture" } } }
]);

// Transaction example

const session = db.getMongo().startSession();
session.startTransaction();
try {
  const sdb = session.getDatabase("plant_health_db_full");
  const usersColl = sdb.users;
  const predsColl = sdb.predictions;

  const userEmail = "test@example.com";
  const userDoc = usersColl.findOne({ email: userEmail });

  if (userDoc) {
    predsColl.deleteMany({ user_id: userDoc._id });
    usersColl.deleteOne({ _id: userDoc._id });
  }

  session.commitTransaction();
  print("Transaction committed.");
} catch (e) {
  print("Transaction aborted:", e);
  session.abortTransaction();
} finally {
  session.endSession();
}
