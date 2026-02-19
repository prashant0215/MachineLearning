package sparkPractice

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._

class SevenDayRollingSum extends App {

  val spark = SparkSession.builder()
    .appName("Signup Analysis")
    .master("local[*]")
    .getOrCreate()

  import spark.implicits._

  val data: Seq[(String, String, String, String)] = Seq(
    ("E001", "U001", "signup", "2024-04-01 08:00:00"),
    ("E002", "U002", "signup", "2024-04-01 09:15:00"),
    ("E003", "U003", "signup", "2024-04-02 10:30:00"),
    ("E004", "U004", "signup", "2024-04-03 11:45:00"),
    ("E005", "U005", "signup", "2024-04-05 14:20:00"),
    ("E006", "U006", "signup", "2024-04-06 16:10:00"),
    ("E007", "U007", "signup", "2024-04-07 18:05:00"),
    ("E008", "U008", "signup", "2024-04-08 09:00:00"),
    ("E009", "U009", "signup", "2024-04-10 12:30:00"),
    ("E010", "U010", "signup", "2024-04-11 15:15:00"),
    ("E011", "U011", "signup", "2024-04-12 17:20:00"),
    ("E012", "U012", "signup", "2024-04-13 19:00:00"),
    ("E013", "U013", "signup", "2024-04-14 20:10:00")
  )

  val df = data.toDF("event_id","user_id", "event_type", "event_ts")

  val df1 = df.withColumn("event_ts", to_timestamp(col("event_ts")))

  //handling gaps
  //val gapsDf =

}
