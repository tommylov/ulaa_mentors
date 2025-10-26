from pathlib import Path
from typing import Optional
import pandas as pd

# /D:/tommy/code/ulaa_mentors/mentor_match.py


def load_users(csv_path: Path | str) -> pd.DataFrame:
    """
    Load mentoring-program-all-users_v2.csv into a pandas DataFrame.

    Args:
        csv_path (Path | str): path to the CSV file.

    Returns:
        pd.DataFrame: Loaded users table.

    Raises:
        FileNotFoundError: if the CSV cannot be found.
        pd.errors.ParserError: if pandas fails to parse the CSV.
    """
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="cp1252", low_memory=False)

    return df

def fill_missing_roles(df: pd.DataFrame) -> pd.DataFrame:   
    """
    Fill missing Role values based on Affiliation content.

    Args:
        df (pd.DataFrame): DataFrame containing user data.

    Returns:
        pd.DataFrame: DataFrame with filled Role values.
    """
    role = df["Role"].astype("string")
    missing_role = role.isna() | (role.str.strip() == "")
    print("Missing roles at start:", missing_role.value_counts().get(True, 0))
    
    affiliation = df["Affiliation"].astype("string").fillna("")
    is_student = affiliation.str.lower().str.contains("student", na=False)
    df.loc[missing_role & is_student, "Role"] = "Mentee"
    
    is_alumni = affiliation.str.lower() == "alumni"
    df.loc[missing_role & is_alumni, "Role"] = "Mentor"

    role = df["Role"].astype("string")
    missing_role = role.isna() | (role.str.strip() == "")
    print("Missing roles at end:", missing_role.value_counts().get(True, 0))
    
    return df 
  
def split_tokens(value) -> set:
    """
    Split a semicolon-separated string into a normalized set of tokens.
    Handles NaN/None and ignores empty tokens.
    """
    if pd.isna(value):
        return set()
    parts = [p.strip().lower() for p in str(value).split(";")]
    return {p for p in parts if p}

def score_between(mentee_row, mentor_row) -> float:
    mentee_fields = split_tokens(mentee_row.get("FieldsOfStudy", ""))
    mentee_goals = split_tokens(mentee_row.get("AlumniServices_StudentGoals", ""))
    mentee_communication = split_tokens(mentee_row.get("CommunicationMethods", ""))
    mentor_fields = split_tokens(mentor_row.get("FieldsOfStudy", ""))
    mentor_expertise = split_tokens(mentor_row.get("AlumniServices_StudentGoals", ""))
    mentor_communication = split_tokens(mentor_row.get("CommunicationMethods", ""))

    # Find the intersections between mentee and mentor
    field_overlap = len(mentee_fields & mentor_fields)
    goal_overlap = len(mentee_goals & mentor_expertise)
    communication_overlap = len(mentee_communication & mentor_communication)
    
    # Compute weighted score
    score = (2.0 * field_overlap) + (1.5 * communication_overlap) + (1.0 * goal_overlap)

    # Ensure at least one field overlap for a valid match
    score = -1 if field_overlap == 0 else score

    return score

def find_best_mentor(mentees_df: pd.DataFrame, mentors_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each mentee, find the best mentor based on overlapping FieldsOfStudy and AlumniServices_StudentGoals.

    Args:
        mentees_df (pd.DataFrame): DataFrame containing mentees.
        mentors_df (pd.DataFrame): DataFrame containing mentors.

    Returns:
        pd.DataFrame: DataFrame with mentees and their best matched mentors.
    """
    matches = []

    # Initialize mentor capacity (max 2 mentees each).
    mentor_capacity: dict = {}
    mentor_map: dict = {}  # mentor_id -> mentor Series
    for _, mentor in mentors_df.iterrows():
        mentor_id = mentor.get("UniqueId")
        mentor_limit = mentor.get("PersonalMentoringLimit")
        mentor_capacity[mentor_id] = 2 if mentor_limit > 2 else mentor_limit  # Make sure mentor limit is at most 2
        mentor_map[mentor_id] = mentor

    # Prepare mentees pool (keep indices to preserve original order)
    mentee_indices = list(mentees_df.index)
    assigned: dict = {}  # mentee_idx -> mentor_id

    # Phase 1: ensure each mentor has at least one mentee when possible
    remaining_mentees = set(mentee_indices)
    for mentor_id, mentor_row in mentor_map.items():
        if not remaining_mentees:
            break
        # find best mentee for this mentor among remaining mentees
        best_mi = None
        best_score = -1
        for mi in list(remaining_mentees):
            mentee_row = mentees_df.loc[mi]
            s = score_between(mentee_row, mentor_row)
            if s > best_score:
                best_score = s
                best_mi = mi

        if best_mi is not None:
            assigned[best_mi] = mentor_id
            remaining_mentees.remove(best_mi)
            # decrement capacity
            mentor_capacity[mentor_id] -= 1

    # Phase 2: assign remaining mentees greedily (respecting remaining capacities)
    for mi in list(remaining_mentees):
        mentee_row = mentees_df.loc[mi]
        best_mentor_id = None
        best_score = -1
        for mentor_id, cap in mentor_capacity.items():
            if cap <= 0:
                continue
            mentor_row = mentor_map[mentor_id]
            s = score_between(mentee_row, mentor_row)
            if s > best_score:
                best_score = s
                best_mentor_id = mentor_id

        if best_mentor_id is not None:
            assigned[mi] = best_mentor_id
            mentor_capacity[best_mentor_id] -= 1

    # Build matches in the original mentee order
    for mi in mentee_indices:
        mentee = mentees_df.loc[mi]
        mentor_id = assigned.get(mi)
        if mentor_id is not None:
            mentor = mentor_map[mentor_id]
            s = score_between(mentee, mentor)
            matches.append({
                "MenteeName": mentee["UserName"],
                "MenteeEmail": mentee["Email"],
                "MenteeFields": mentee["FieldsOfStudy"],
                "MenteeGoals": mentee["AlumniServices_StudentGoals"],
                "MenteeCommunication": mentee["CommunicationMethods"],
                "MentorName": mentor["UserName"],
                "MentorEmail": mentor["Email"],
                "MentorFields": mentor["FieldsOfStudy"],
                "MentorExpertise": mentor["AlumniServices_StudentGoals"],
                "MentorCommunication": mentor["CommunicationMethods"],
                "MentorLimit": mentor["PersonalMentoringLimit"],
                "Score": s,
            })
        else:
            matches.append({
                "MenteeName": mentee["UserName"],
                "MenteeEmail": mentee["Email"],
                "MenteeFields": mentee["FieldsOfStudy"],
                "MenteeGoals": mentee["AlumniServices_StudentGoals"],
                "MenteeCommunication": mentee["CommunicationMethods"],
                "MentorName": None,
                "MentorLastName": None,
                "MentorFields": None,
                "MentorExpertise": None,
                "MentorCommunication": None,
                "MentorLimit": 0,
                "Score": 0,
            })

    return pd.DataFrame(matches)

def check_matches(matched_df: pd.DataFrame) -> None:
    """
    Check the matched DataFrame for any mentors that don't have any FieldsOfStudy in common.

    Args:
        matched_df (pd.DataFrame): DataFrame containing mentee-mentor matches. 
    """
    for _, row in matched_df.iterrows():
        mentor_fields = split_tokens(row.get("MentorFields", ""))
        mentee_fields = split_tokens(row.get("MenteeFields", ""))
        if mentor_fields and mentee_fields:
            overlap = mentor_fields & mentee_fields
            if not overlap:
                print(f"Warning: Mentee {row['MenteeName']} matched with Mentor {row['MentorName']} has no FieldsOfStudy in common.")

def verify_all_mentors_matched(matched_df: pd.DataFrame, mentors_df: pd.DataFrame) -> None:
    """
    Verify that all mentors have at least one mentee assigned.

    Args:
        matched_df (pd.DataFrame): DataFrame containing mentee-mentor matches.
        mentors_df (pd.DataFrame): DataFrame containing mentors.
    """
    assigned_mentors = set(matched_df["MentorName"].dropna().unique())
    all_mentors = set(mentors_df["UserName"].dropna().unique())

    for mentor in all_mentors:
        if mentor not in assigned_mentors:
            print(f"Warning: Mentor {mentor} has no mentees assigned.") 

def verify_all_mentees_matched(matched_df: pd.DataFrame, mentees_df: pd.DataFrame) -> None:
    """
    Verify that all mentees have been matched with a mentor.

    Args:
        matched_df (pd.DataFrame): DataFrame containing mentee-mentor matches.
        mentees_df (pd.DataFrame): DataFrame containing mentees.
    """
    assigned_mentees = set(matched_df["MenteeName"].dropna().unique())
    all_mentees = set(mentees_df["UserName"].dropna().unique())

    for mentee in all_mentees:
        if mentee not in assigned_mentees:
            print(f"Warning: Mentee {mentee} has not been matched with any mentor.") 


if __name__ == "__main__":
    try:
        df = load_users("mentoring-program-all-users_v2.csv")

        # create another dataframe with only mentors
        mentors_df = df[df["Role"] == "Mentor"]

        #create another dataframe with only mentees
        mentees_df = df[df["Role"] == "Mentee"]

        matched_df = find_best_mentor(mentees_df, mentors_df)

    except Exception as e:
        print(f"Error loading CSV: {e}")